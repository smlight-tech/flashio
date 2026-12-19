# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for vendor-agnostic backend/probe dispatch and session factory."""

from __future__ import annotations

from collections.abc import Buffer, Sequence
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import pytest
from wirespec import FirmwareFormat

import flashio
from flashio import (
    AppInfo,
    AutoProbeResult,
    BackendEntry,
    EspBackend,
    FirmwareImage,
    FlashSession,
    GeckoBackend,
    MemoryTransport,
    NoopReset,
    ProfileRegistry,
    SblBackend,
    SerialTransport,
    TargetInfo,
    TcpTransport,
    WriteProgressCallback,
    auto_probe,
    create_backend,
    create_session,
    default_probes_for_backend,
    dispatch,
    get_backend_entry,
    list_backends,
    list_probes,
    open_session,
    register_backend,
    register_probe,
)
from flashio.backends.base import BackendRegistry, EraseMode
from flashio.probes.base import ProbeRegistry
from flashio.transport.base import ByteTransport


class _DummyProbe:
    def __init__(self, name: str = "dummy_probe", backend_name: str = "dummy_backend") -> None:
        self._name = name
        self._backend_name = backend_name
        self.entered = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def default_baudrates(self) -> tuple[int, ...]:
        return (115200,)

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        _ = transport
        return AppInfo(protocol=self._name, bootloader_backend=self._backend_name)

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        _ = transport
        self.entered = True
        return None


class _DummyBackend:
    def __init__(self, *, name: str = "dummy_backend", tag: str = "default") -> None:
        self._name = name
        self.tag = tag
        self.calls: list[str] = []

    @property
    def name(self) -> str:
        return self._name

    async def connect(self, transport: ByteTransport) -> None:
        _ = transport
        self.calls.append("connect")

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        _ = transport
        self.calls.append("identify")
        return TargetInfo(backend=self._name, chip_name=self._name, flash_size=0x10000)

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        _ = (target, image, force)
        self.calls.append("validate")

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: EraseMode = "full",
    ) -> None:
        _ = (transport, target, image, mode)
        self.calls.append("erase")

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        _ = (transport, target, image)
        self.calls.append("write")
        if on_progress is not None:
            on_progress(4, 4)

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        _ = (transport, target, image)
        self.calls.append("verify")

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        _ = (transport, target)
        self.calls.append("reset")


@pytest.fixture
def isolated_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Snapshot and restore global dispatch registries around mutating tests."""
    monkeypatch.setattr(dispatch, "_BACKEND_ENTRIES", dict(dispatch._BACKEND_ENTRIES))
    monkeypatch.setattr(dispatch, "_PROBE_FACTORIES", dict(dispatch._PROBE_FACTORIES))


def test_builtin_registrations_and_exports() -> None:
    assert flashio.open_session is open_session
    assert flashio.create_session is open_session
    assert create_session is open_session

    assert list_backends() == ("sbl", "gecko", "esp")
    assert list_probes() == ("zerostack", "ezsp", "znp", "spinel", "gecko_bootloader")

    assert default_probes_for_backend("sbl") == ("zerostack", "znp", "spinel")
    assert default_probes_for_backend("gecko") == ("gecko_bootloader", "ezsp", "spinel", "zerostack")
    assert default_probes_for_backend("esp") == ()

    sbl_entry = get_backend_entry("sbl")
    assert isinstance(sbl_entry, BackendEntry)
    assert sbl_entry.name == "sbl"
    assert sbl_entry.factory is SblBackend


def test_create_backend_and_unknown_lookup() -> None:
    sbl = create_backend("sbl", sync_timeout=0.75)
    assert isinstance(sbl, SblBackend)
    assert sbl._sync_timeout == 0.75

    gecko = create_backend("gecko", xmodem_timeout=0.25)
    assert isinstance(gecko, GeckoBackend)
    assert gecko._xmodem_timeout == 0.25

    esp = create_backend("esp", sync_attempts=3)
    assert isinstance(esp, EspBackend)
    assert esp._sync_attempts == 3

    with pytest.raises(KeyError, match=r"Unknown backend 'nope'"):
        get_backend_entry("nope")

    with pytest.raises(KeyError, match=r"Unknown backend 'nope'"):
        create_backend("nope")


def test_custom_registration_validation_and_replace(isolated_dispatch: None) -> None:
    _ = isolated_dispatch

    register_probe("dummy_probe", _DummyProbe)
    register_backend("dummy_backend", _DummyBackend, default_probes=("dummy_probe",))

    assert "dummy_probe" in list_probes()
    assert "dummy_backend" in list_backends()
    assert default_probes_for_backend("dummy_backend") == ("dummy_probe",)

    with pytest.raises(ValueError, match=r"Probe 'dummy_probe' is already registered"):
        register_probe("dummy_probe", _DummyProbe)

    with pytest.raises(ValueError, match=r"Backend 'dummy_backend' is already registered"):
        register_backend("dummy_backend", _DummyBackend)

    register_probe("dummy_probe", lambda: _DummyProbe(name="dummy_probe"), replace=True)
    register_backend(
        "dummy_backend",
        lambda **kw: _DummyBackend(tag=str(kw.get("tag", "replaced"))),
        default_probes=("dummy_probe",),
        replace=True,
    )
    created = create_backend("dummy_backend", tag="custom")
    assert isinstance(created, _DummyBackend)
    assert created.tag == "custom"

    with pytest.raises(ValueError, match=r"Backend name must be a non-empty string"):
        register_backend("   ", _DummyBackend)

    with pytest.raises(ValueError, match=r"Probe name must be a non-empty string"):
        register_probe("", _DummyProbe)

    with pytest.raises(ValueError, match=r"Probe name must be a non-empty string"):
        register_backend("bad_probes", _DummyBackend, default_probes=(" ",))


def test_open_session_transport_resolution() -> None:
    mem = MemoryTransport()
    sess_mem = open_session(mem, backend="esp")
    assert isinstance(sess_mem, FlashSession)
    assert sess_mem.transport is mem

    sess_tcp = open_session("socket://127.0.0.1:6638", backend="gecko", connect_timeout=1.5)
    assert isinstance(sess_tcp.transport, TcpTransport)
    assert sess_tcp.transport.host == "127.0.0.1"
    assert sess_tcp.transport.port == 6638
    assert sess_tcp.transport._connect_timeout == 1.5

    sess_serial = open_session(Path("/dev/ttyUSB0"), backend="sbl", baudrate=57600)
    assert isinstance(sess_serial.transport, SerialTransport)
    assert sess_serial.transport.url == str(Path("/dev/ttyUSB0"))
    assert sess_serial.transport.baudrate == 57600


def test_open_session_default_and_explicit_probes_and_kwargs() -> None:
    gecko_session = open_session(MemoryTransport(), backend="gecko", xmodem_timeout=0.4)
    assert gecko_session.probes.names() == ("gecko_bootloader", "ezsp", "spinel", "zerostack")
    gecko_driver = gecko_session.backends.get("gecko")
    assert isinstance(gecko_driver, GeckoBackend)
    assert gecko_driver._xmodem_timeout == 0.4

    sbl_session = open_session(MemoryTransport(), backend="sbl", sync_timeout=0.6)
    assert sbl_session.probes.names() == ("zerostack", "znp", "spinel")
    sbl_driver = sbl_session.backends.get("sbl")
    assert isinstance(sbl_driver, SblBackend)
    assert sbl_driver._sync_timeout == 0.6

    esp_session = open_session(MemoryTransport(), backend="esp", sync_attempts=2)
    assert esp_session.probes.names() == ()
    esp_driver = esp_session.backends.get("esp")
    assert isinstance(esp_driver, EspBackend)
    assert esp_driver._sync_attempts == 2

    override_session = open_session(
        MemoryTransport(),
        backend="gecko",
        probes=("ezsp",),
        profiles=ProfileRegistry(),
    )
    assert override_session.probes.names() == ("ezsp",)

    all_session = open_session(MemoryTransport())
    assert all_session.probes.names() == ("zerostack", "ezsp", "znp", "spinel", "gecko_bootloader")
    assert all_session.backends.names() == ("sbl", "gecko", "esp")

    with pytest.raises(ValueError, match=r"backend_kwargs require an explicit backend name"):
        open_session(MemoryTransport(), sync_timeout=0.5)

    with pytest.raises(KeyError, match=r"Unknown backend 'missing'"):
        open_session(MemoryTransport(), backend="missing")

    with pytest.raises(KeyError, match=r"Unknown probe 'missing_probe'"):
        open_session(MemoryTransport(), backend="gecko", probes=("missing_probe",))


def test_open_session_plugin_fallback_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    plugin_probe = _DummyProbe(name="ep_probe", backend_name="ep_backend")
    plugin_probe_two = _DummyProbe(name="ep_probe_two", backend_name="ep_backend")
    plugin_backend = _DummyBackend(name="ep_backend", tag="plugin")

    def fake_probe_eps(self: ProbeRegistry, *, group: str | None = None, replace: bool = False) -> Sequence[str]:
        _ = (group, replace)
        self.register(plugin_probe, replace=True)
        self.register(plugin_probe_two, replace=True)
        return ("ep_probe", "ep_probe_two")

    def fake_backend_eps(self: BackendRegistry, *, group: str | None = None, replace: bool = False) -> Sequence[str]:
        _ = (group, replace)
        self.register(plugin_backend, replace=True)
        return ("ep_backend",)

    monkeypatch.setattr(ProbeRegistry, "load_entry_points", fake_probe_eps)
    monkeypatch.setattr(BackendRegistry, "load_entry_points", fake_backend_eps)

    sess = open_session(MemoryTransport(), backend="ep_backend", probes=("ep_probe", "ep_probe_two"))
    assert sess.backends.get("ep_backend") is plugin_backend
    assert sess.probes.get("ep_probe") is plugin_probe
    assert sess.probes.get("ep_probe_two") is plugin_probe_two

    sess_default_probes = open_session(MemoryTransport(), backend="ep_backend")
    assert "ep_probe" in sess_default_probes.probes

    with pytest.raises(ValueError, match=r"Plugin backend 'ep_backend' does not accept factory kwargs"):
        open_session(MemoryTransport(), backend="ep_backend", tag="bad")

    # Exercise load_plugins=False branch for both builders.
    probe_reg = dispatch._build_probe_registry(None, load_plugins=False)
    assert "ep_probe" not in probe_reg
    with pytest.raises(KeyError, match=r"Unknown probe 'ep_probe'"):
        dispatch._build_probe_registry(("ep_probe",), load_plugins=False)

    backend_reg = dispatch._build_backend_registry(None, {}, load_plugins=False)
    assert "ep_backend" not in backend_reg


async def test_open_session_end_to_end_custom_backend_and_probe(isolated_dispatch: None) -> None:
    _ = isolated_dispatch

    probe_instance = _DummyProbe(name="custom_probe", backend_name="custom_backend")
    created_backends: list[_DummyBackend] = []

    def make_backend(**kwargs: Any) -> _DummyBackend:
        drv = _DummyBackend(name="custom_backend", tag=str(kwargs.get("tag", "unset")))
        created_backends.append(drv)
        return drv

    register_probe("custom_probe", lambda: probe_instance)
    register_backend("custom_backend", make_backend, default_probes=("custom_probe",))

    transport = MemoryTransport()
    session = open_session(
        transport,
        backend="custom_backend",
        reset=NoopReset(),
        tag="v1",
    )
    image = FirmwareImage(
        format=FirmwareFormat.RAW_BIN,
        raw=b"\x01\x02\x03\x04",
    )

    async with transport:
        result = await session.flash(image, backend="custom_backend", entry_mode="app_only")
    assert result.target.backend == "custom_backend"
    assert result.target.chip_name == "custom_backend"
    assert result.probe is not None
    assert result.probe.app.protocol == "custom_probe"
    assert result.probe.entered_bootloader is True
    assert probe_instance.entered is True
    assert len(created_backends) == 1
    assert created_backends[0].tag == "v1"
    assert created_backends[0].calls == ["connect", "identify", "validate", "erase", "write", "verify", "reset"]


# --- auto_probe tests -------------------------------------------------------------------------

# Standard Z-Stack MT SYS_PING (FE 00 21 01 20) -> SRSP capabilities=0x0019 (non-ZeroStack).
_MT_SYS_PING_REQ = bytes.fromhex("fe 00 21 01 20")
_MT_SYS_PING_SRSP = bytes.fromhex("fe 02 61 01 19 00 7b")
# ASHv2 RST frame (1A C0 38 BC 7E).
_ASH_RST_FRAME = bytes.fromhex("1a c0 38 bc 7e")
# Spinel HDLC-Lite PROP_VALUE_GET(PROTOCOL_VERSION) -> PROP_VALUE_IS(4.3) response.
# Header 0x81, CMD 0x06 (VALUE_IS), PROP 0x01 (PROTOCOL_VERSION), major=4, minor=3.
_SPINEL_PROTO_VER_RESP = bytes.fromhex("7e 81 06 01 04 03 db 0a 7e")


async def test_auto_probe_passive_gecko_banner_zero_tx() -> None:
    assert flashio.auto_probe is auto_probe
    assert flashio.AutoProbeResult is AutoProbeResult

    # Passive Gecko sniff runs at 115200 with zero TX bytes.
    transport = MemoryTransport(baudrate=115200)
    transport.feed_rx(b"\r\nGecko Bootloader v2.05.00\r\n1. upload gbl\r\n2. run\r\n3. ebl info\r\nBL > ")

    async with transport:
        result = await auto_probe(transport, bauds=(115200,), passive_timeout_s=0.05, probe_timeout_s=0.02)
        assert transport.dtr_history == []
        assert transport.rts_history == []

    assert result is not None
    assert result.backend == "gecko"
    assert result.probe == "gecko_bootloader"
    assert result.baudrate == 115200
    assert isinstance(result.info, AppInfo)
    assert result.info.version == "2.05.00"
    assert transport.tx_bytes() == b""

    # Passive Gecko sniff does NOT run at 460800.
    high_baud_transport = MemoryTransport(baudrate=460800)
    high_baud_transport.feed_rx(b"\r\nGecko Bootloader v2.05.00\r\nBL > ")
    async with high_baud_transport:
        assert (
            await auto_probe(
                high_baud_transport,
                bauds=(460800,),
                passive_timeout_s=0.02,
                probe_timeout_s=0.015,
            )
            is None
        )


async def test_auto_probe_strict_ordering_460800_then_115200() -> None:
    tx_events: list[tuple[int, str]] = []
    transport: MemoryTransport

    def on_write(data: bytes) -> bytes | None:
        if data == _MT_SYS_PING_REQ:
            tx_events.append((transport.baudrate, "mt_ping"))
        elif data.startswith(b"\x7e") and data.endswith(b"\x7e"):
            tx_events.append((transport.baudrate, "spinel"))
        elif data == _ASH_RST_FRAME:
            tx_events.append((transport.baudrate, "ash_rst"))
        elif data == b"\n":
            tx_events.append((transport.baudrate, "gecko_nl"))
        return None

    transport = MemoryTransport(baudrate=460800, on_write=on_write)
    async with transport:
        result = await auto_probe(
            transport,
            passive_timeout_s=0.005,
            probe_timeout_s=0.015,
        )
        assert transport.dtr_history == []
        assert transport.rts_history == []

    assert result is None
    # Default baud order: 460800 first, then 115200 (restoring 460800 on miss).
    assert transport.baudrate_history == [115200, 460800]

    events_460800 = [kind for baud, kind in tx_events if baud == 460800]
    events_115200 = [kind for baud, kind in tx_events if baud == 115200]

    # At 460800: non-resetting probes (ZeroStack, Spinel, ZNP) run before EZSP (ash_rst is last).
    assert events_460800 == ["mt_ping", "mt_ping", "spinel", "spinel", "spinel", "mt_ping", "ash_rst"]
    assert events_460800[-1] == "ash_rst"
    assert "gecko_nl" not in events_460800

    # At 115200: non-resetting probes (ZNP, Gecko, ZeroStack, Spinel) run before EZSP (ash_rst is last).
    assert events_115200 == ["mt_ping", "gecko_nl", "mt_ping", "mt_ping", "spinel", "spinel", "spinel", "ash_rst"]
    assert events_115200[-1] == "ash_rst"


async def test_auto_probe_matches_znp_before_ash_rst() -> None:
    transport: MemoryTransport

    def on_write(data: bytes) -> bytes | None:
        if transport.baudrate == 115200 and data == _MT_SYS_PING_REQ:
            return _MT_SYS_PING_SRSP
        return None

    transport = MemoryTransport(baudrate=115200, on_write=on_write)
    async with transport:
        result = await auto_probe(
            transport,
            bauds=(115200,),
            passive_timeout_s=0.0,
            probe_timeout_s=0.02,
        )
        assert transport.dtr_history == []
        assert transport.rts_history == []

    assert result is not None
    assert result.backend == "sbl"
    assert result.probe == "znp"
    assert result.baudrate == 115200
    assert isinstance(result.info, AppInfo)
    assert result.info.protocol == "znp"
    assert _ASH_RST_FRAME not in transport.tx_bytes()


async def test_auto_probe_high_baud_460800_spinel_first() -> None:
    transport: MemoryTransport

    def on_write(data: bytes) -> bytes | None:
        if transport.baudrate == 460800 and data.startswith(b"\x7e") and data.endswith(b"\x7e"):
            return _SPINEL_PROTO_VER_RESP
        return None

    transport = MemoryTransport(baudrate=460800, on_write=on_write)
    async with transport:
        result = await auto_probe(
            transport,
            probes=("spinel", "znp", "ezsp"),
            passive_timeout_s=0.0,
            probe_timeout_s=0.02,
        )
        assert transport.dtr_history == []
        assert transport.rts_history == []

    assert result is not None
    assert result.probe == "spinel"
    assert result.baudrate == 460800
    # Matched at 460800 without ever dropping to 115200.
    assert transport.baudrate_history == []
    assert _ASH_RST_FRAME not in transport.tx_bytes()


async def test_auto_probe_candidate_filtering_and_backend_inference() -> None:
    # ESP backend has no non-destructive app probes -> immediate None, zero TX.
    esp_transport = MemoryTransport(baudrate=115200)
    async with esp_transport:
        assert await auto_probe(esp_transport, backends=("esp",)) is None
    assert esp_transport.tx_bytes() == b""

    # SBL backend excludes gecko_bootloader passive sniff and ASH RST.
    sbl_transport = MemoryTransport(baudrate=115200)
    sbl_transport.feed_rx(b"Gecko Bootloader v2.05.00\r\nBL > ")
    async with sbl_transport:
        assert (
            await auto_probe(
                sbl_transport,
                backends=("sbl",),
                bauds=(115200,),
                passive_timeout_s=0.01,
                probe_timeout_s=0.01,
            )
            is None
        )
    assert _ASH_RST_FRAME not in sbl_transport.tx_bytes()
    assert b"\n" not in sbl_transport.tx_bytes()

    # Narrowing backends=("gecko",) with probes=("spinel",) at 460800 infers backend="gecko".
    def spinel_reply(data: bytes) -> bytes | None:
        if data.startswith(b"\x7e") and data.endswith(b"\x7e"):
            return _SPINEL_PROTO_VER_RESP
        return None

    spinel_transport = MemoryTransport(baudrate=460800, on_write=spinel_reply)
    async with spinel_transport:
        res = await auto_probe(
            spinel_transport,
            backends=("gecko",),
            probes=("spinel",),
            passive_timeout_s=0.0,
            probe_timeout_s=0.03,
        )
    assert res is not None
    assert res.backend == "gecko"
    assert res.probe == "spinel"
    assert res.baudrate == 460800
    assert _MT_SYS_PING_REQ not in spinel_transport.tx_bytes()
    assert _ASH_RST_FRAME not in spinel_transport.tx_bytes()


async def test_auto_probe_url_two_pass_fallback_and_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Pass 1 receives RX bytes (unrecognized) -> stops immediately, never runs Pass 2.
    calls: list[dict[str, Any]] = []
    transports: list[MemoryTransport] = []

    def fake_from_url_rx_seen(url: str | Path, **kwargs: Any) -> MemoryTransport:
        calls.append({"url": url, **kwargs})
        tx = MemoryTransport(baudrate=int(kwargs.get("baudrate", 460800)), on_write=lambda _d: b"\x00\x01")
        transports.append(tx)
        return tx

    monkeypatch.setattr(dispatch, "transport_from_url", fake_from_url_rx_seen)

    res = await auto_probe("/dev/ttyUSB0", probes=("spinel",), passive_timeout_s=0.0, probe_timeout_s=0.01)
    assert res is None
    assert len(calls) == 1
    assert calls[0]["url"] == "/dev/ttyUSB0"
    assert calls[0]["baudrate"] == 460800
    assert calls[0]["initial_dtr"] is False
    assert calls[0]["initial_rts"] is False
    assert transports[0].closed is True
    assert transports[0].dtr_history == []
    assert transports[0].rts_history == []

    # 2. Pass 1 gets 0 RX bytes (CTS-gated EFR32 stick) -> retries Pass 2 with (True, True) and matches.
    calls.clear()
    transports.clear()

    def fake_from_url_cts_gated(url: str | Path, **kwargs: Any) -> MemoryTransport:
        calls.append({"url": url, **kwargs})
        rts_high = kwargs.get("initial_rts") is True

        def _reply(data: bytes) -> bytes | None:
            if rts_high and data.startswith(b"\x7e") and data.endswith(b"\x7e"):
                return _SPINEL_PROTO_VER_RESP
            return None

        tx = MemoryTransport(baudrate=int(kwargs.get("baudrate", 460800)), on_write=_reply)
        transports.append(tx)
        return tx

    monkeypatch.setattr(dispatch, "transport_from_url", fake_from_url_cts_gated)

    res_p2 = await auto_probe("/dev/ttyUSB0", probes=("spinel",), passive_timeout_s=0.0, probe_timeout_s=0.015)
    assert res_p2 is not None
    assert res_p2.probe == "spinel"
    assert res_p2.baudrate == 460800
    assert [(c["initial_dtr"], c["initial_rts"]) for c in calls] == [(False, False), (True, True)]
    assert all(t.closed for t in transports)
    assert all(t.dtr_history == [] and t.rts_history == [] for t in transports)

    # 3. Explicit initial_dtr / initial_rts override runs a single pass even on 0 RX bytes.
    calls.clear()
    transports.clear()

    def fake_from_url_silent(url: str | Path, **kwargs: Any) -> MemoryTransport:
        calls.append({"url": url, **kwargs})
        tx = MemoryTransport(baudrate=int(kwargs.get("baudrate", 460800)))
        transports.append(tx)
        return tx

    monkeypatch.setattr(dispatch, "transport_from_url", fake_from_url_silent)

    res_override = await auto_probe(
        "/dev/ttyUSB0",
        probes=("spinel",),
        passive_timeout_s=0.0,
        probe_timeout_s=0.01,
        initial_dtr=False,
        initial_rts=True,
    )
    assert res_override is None
    assert len(calls) == 1
    assert (calls[0]["initial_dtr"], calls[0]["initial_rts"]) == (False, True)
    assert transports[0].closed is True
    assert transports[0].dtr_history == []
    assert transports[0].rts_history == []


async def test_auto_probe_restores_baudrate_on_miss_and_validates_args(isolated_dispatch: None) -> None:
    _ = isolated_dispatch

    transport = MemoryTransport(baudrate=57600)
    async with transport:
        res = await auto_probe(
            transport,
            probes=("spinel", "znp"),
            passive_timeout_s=0.0,
            probe_timeout_s=0.01,
        )
        assert transport.dtr_history == []
        assert transport.rts_history == []
    assert res is None
    assert transport.baudrate == 57600
    assert transport.baudrate_history == [460800, 115200, 57600]

    # Custom probe + non-serial ByteTransport deduplication.
    register_probe("custom_auto", lambda: _DummyProbe(name="custom_auto", backend_name=""))

    class _PlainTransport:
        def __init__(self) -> None:
            self.cleared = 0

        async def open(self) -> None:
            return None

        async def close(self, *, clear_lines: bool = True) -> None:
            _ = clear_lines

        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            _ = (n, timeout)
            return b""

        async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
            _ = (n, timeout)
            return b""

        async def write(self, data: Buffer) -> None:
            _ = data

        async def drain(self) -> None:
            return None

        async def clear_rx(self) -> None:
            self.cleared += 1

        async def __aenter__(self) -> Self:
            await self.open()
            return self

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> None:
            _ = (exc_type, exc, tb)
            await self.close()

    plain = _PlainTransport()
    res_plain = await auto_probe(
        plain,
        probes=("custom_auto",),
        bauds=(115200, 460800),
        passive_timeout_s=0.0,
        probe_timeout_s=0.02,
    )
    assert res_plain is not None
    assert res_plain.probe == "custom_auto"
    assert res_plain.backend is None
    assert plain.cleared == 1

    with pytest.raises(ValueError, match=r"passive_timeout_s"):
        await auto_probe(MemoryTransport(), passive_timeout_s=-0.1)

    with pytest.raises(ValueError, match=r"probe_timeout_s"):
        await auto_probe(MemoryTransport(), probe_timeout_s=0.0)

    with pytest.raises(ValueError, match=r"bauds must be a non-empty"):
        await auto_probe(MemoryTransport(), bauds=())

    with pytest.raises(ValueError, match=r"baudrate must be a positive int"):
        await auto_probe(MemoryTransport(), bauds=(0,))

    with pytest.raises(KeyError, match=r"Unknown backend 'nope'"):
        await auto_probe(MemoryTransport(), backends=("nope",))

    with pytest.raises(KeyError, match=r"Unknown probe 'nope'"):
        await auto_probe(MemoryTransport(), probes=("nope",))


@pytest.mark.parametrize("baud", [115200, 460800])
async def test_auto_probe_detects_ezsp_with_slow_rstack(baud: int) -> None:
    import asyncio

    from test_ezsp_probe import _FakeEzspNcp

    ncp = _FakeEzspNcp(protocol_version=13)
    loop = asyncio.get_running_loop()
    transport: MemoryTransport

    def _delayed_rstack(data: bytes) -> bytes | None:
        if transport.baudrate != baud:
            return None
        out = ncp.feed(data)
        if out and data.startswith(b"\x1a\xc0"):
            loop.call_later(0.15, transport.feed_rx, out)
            return None
        return out

    transport = MemoryTransport(baudrate=115200, on_write=_delayed_rstack)
    async with transport:
        hit = await auto_probe(transport, passive_timeout_s=0.0)
    assert hit is not None
    assert hit.probe == "ezsp"
    assert hit.backend == "gecko"
    assert hit.baudrate == baud
    assert ncp.reset_count == 1


@pytest.mark.parametrize("baud", [115200, 460800])
async def test_auto_probe_detects_ezsp_by_default_at_baud(baud: int) -> None:
    from test_ezsp_probe import _FakeEzspNcp

    ncp = _FakeEzspNcp(protocol_version=13)
    transport = MemoryTransport(baudrate=baud, on_write=ncp.feed)
    async with transport:
        hit = await auto_probe(
            transport,
            bauds=(baud,),
            passive_timeout_s=0.0,
            probe_timeout_s=0.05,
        )
    assert hit is not None
    assert hit.probe == "ezsp"
    assert hit.backend == "gecko"
    assert hit.baudrate == baud
    assert ncp.reset_count == 1


@pytest.mark.parametrize(
    ("probe_name", "baud", "expected_backend", "reply_fn"),
    [
        pytest.param(
            "znp",
            500000,
            "sbl",
            lambda d: _MT_SYS_PING_SRSP if d == _MT_SYS_PING_REQ else None,
            id="znp-500000",
        ),
        pytest.param(
            "spinel",
            115200,
            None,
            lambda d: _SPINEL_PROTO_VER_RESP if d.startswith(b"\x7e") and d.endswith(b"\x7e") else None,
            id="spinel-115200",
        ),
        pytest.param(
            "gecko_bootloader",
            230400,
            "gecko",
            lambda d: b"\r\nGecko Bootloader v2.05.00\r\nBL > " if d == b"\n" else None,
            id="gecko-230400",
        ),
    ],
)
async def test_auto_probe_explicit_probe_at_non_default_baud(
    probe_name: str,
    baud: int,
    expected_backend: str | None,
    reply_fn: Any,
) -> None:
    transport = MemoryTransport(baudrate=baud, on_write=reply_fn)
    async with transport:
        hit = await auto_probe(
            transport,
            probes=(probe_name,),
            bauds=(baud,),
            passive_timeout_s=0.0,
            probe_timeout_s=0.05,
        )
    assert hit is not None
    assert hit.probe == probe_name
    assert hit.backend == expected_backend
    assert hit.baudrate == baud


@pytest.mark.parametrize("mode_name", ["ZNP", "OT_RCP"])
async def test_auto_probe_zerostack_30ms_rtt(mode_name: str) -> None:
    import asyncio

    from test_probes_and_runtime import _MockDevice
    from wirespec.runtime import RuntimeMode

    mode = RuntimeMode[mode_name]
    loop = asyncio.get_running_loop()
    dev = _MockDevice(active=mode)
    t: MemoryTransport

    def _delayed_reply(data: bytes) -> bytes | None:
        out = dev.feed(data)
        if out:
            loop.call_later(0.030, t.feed_rx, out)
        return None

    t = MemoryTransport(baudrate=460800, on_write=_delayed_reply)
    async with t:
        hit = await auto_probe(t, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.1)
    assert hit is not None
    assert hit.probe == "zerostack"
    assert hit.backend is None
    assert hit.info.metadata["active_runtime"] == mode.name


async def test_auto_probe_passive_gecko_sniff_propagates_transport_error() -> None:
    from flashio.errors import TransportError

    class _DeadTransport(MemoryTransport):
        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            _ = (n, timeout)
            raise TransportError("link dropped")

    dead = _DeadTransport(baudrate=115200)
    async with dead:
        with pytest.raises(TransportError, match="link dropped"):
            await auto_probe(dead, probes=("gecko_bootloader",), bauds=(115200,), passive_timeout_s=0.05)
    # Must fail during passive sniff before any active probe transmits '\n'.
    assert dead.tx_bytes() == b""


async def test_auto_probe_restores_baudrate_when_probe_raises_transport_error() -> None:
    from flashio.errors import TransportError

    class _FailAtHighBaud(MemoryTransport):
        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            if self.baudrate == 460800:
                raise TransportError("link dropped at 460800")
            return await super().read(n, timeout=timeout)

    transport = _FailAtHighBaud(baudrate=115200)
    async with transport:
        with pytest.raises(TransportError, match="link dropped at 460800"):
            await auto_probe(
                transport,
                probes=("znp",),
                bauds=(460800,),
                passive_timeout_s=0.0,
                probe_timeout_s=0.05,
            )
    assert transport.baudrate == 115200
    assert transport.baudrate_history == [460800, 115200]


@pytest.mark.parametrize(
    ("target", "expected_timeout"),
    [
        pytest.param("socket://192.0.2.50:6638", 0.5, id="socket-url"),
        pytest.param("tcp://192.0.2.50:6638", 0.5, id="tcp-url"),
        pytest.param("rfc2217://192.0.2.50:2217", 0.5, id="rfc2217-url"),
        pytest.param("/dev/ttyUSB0", 0.05, id="serial-path"),
        pytest.param(TcpTransport("127.0.0.1", 6638), 0.5, id="tcp-transport"),
        pytest.param(SerialTransport("rfc2217://127.0.0.1:2217"), 0.5, id="rfc2217-transport"),
        pytest.param(SerialTransport("/dev/ttyUSB0"), 0.05, id="serial-transport"),
        pytest.param(MemoryTransport(), 0.05, id="memory-transport"),
    ],
)
def test_default_probe_timeout_network_vs_serial(
    target: ByteTransport | str,
    expected_timeout: float,
) -> None:
    assert dispatch._default_probe_timeout_s(target) == expected_timeout


@pytest.mark.parametrize("url", ["socket://192.0.2.50:6638", "/dev/ttyUSB0"])
async def test_auto_probe_explicit_timeout_overrides_default(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
) -> None:
    observed_timeouts: list[float] = []
    real_instantiate = dispatch._instantiate_probe_for_auto

    def _spy_instantiate(name: str, timeout: float) -> Any:
        observed_timeouts.append(timeout)
        return real_instantiate(name, timeout)

    def _fake_from_url(u: str | Path, **_kwargs: Any) -> MemoryTransport:
        del u
        return MemoryTransport(baudrate=460800, on_write=lambda d: _MT_SYS_PING_SRSP if d == _MT_SYS_PING_REQ else None)

    monkeypatch.setattr(dispatch, "_instantiate_probe_for_auto", _spy_instantiate)
    monkeypatch.setattr(dispatch, "transport_from_url", _fake_from_url)

    hit = await auto_probe(
        url,
        probes=("znp",),
        bauds=(460800,),
        passive_timeout_s=0.0,
        probe_timeout_s=0.12,
    )
    assert hit is not None
    assert observed_timeouts == [0.12]


@pytest.mark.parametrize(
    ("mode_name", "expected_wire"),
    [
        pytest.param("ZNP", "mt", id="mt-autobaud-retry"),
        pytest.param("OT_RCP", "spinel", id="spinel-autobaud-retry"),
    ],
)
async def test_auto_probe_zerostack_autobaud_retry(mode_name: str, expected_wire: str) -> None:
    from test_probes_and_runtime import _MockDevice
    from wirespec.runtime import RuntimeMode

    mode = RuntimeMode[mode_name]
    dev = _MockDevice(active=mode)
    dropped = False

    def _drop_first(data: bytes) -> bytes | None:
        nonlocal dropped
        is_target_frame = (
            data == _MT_SYS_PING_REQ if expected_wire == "mt" else data.startswith(b"\x7e") and data.endswith(b"\x7e")
        )
        if not dropped and is_target_frame:
            dropped = True
            return None
        return dev.feed(data)

    async with MemoryTransport(baudrate=460800, on_write=_drop_first) as transport:
        hit = await auto_probe(transport, bauds=(460800,), passive_timeout_s=0.0, probe_timeout_s=0.04)
    assert dropped is True
    assert hit is not None
    assert hit.probe == "zerostack"
    assert hit.backend is None
    assert hit.info.metadata["wire_protocol"] == expected_wire
    assert hit.info.metadata["active_runtime"] == mode_name


async def test_auto_probe_zerostack_silent_target_sends_exact_two_attempts_per_wire() -> None:
    tx_frames: list[bytes] = []

    def _record_tx(data: bytes) -> None:
        tx_frames.append(data)

    async with MemoryTransport(baudrate=460800, on_write=_record_tx) as t_silent:
        hit = await auto_probe(
            t_silent,
            probes=("zerostack",),
            bauds=(460800,),
            passive_timeout_s=0.0,
            probe_timeout_s=0.02,
        )
    assert hit is None
    assert len(tx_frames) == 4
    assert tx_frames[:2] == [_MT_SYS_PING_REQ, _MT_SYS_PING_REQ]
    assert all(f.startswith(b"\x7e") and f.endswith(b"\x7e") for f in tx_frames[2:])


async def test_auto_probe_znp_slow_ping_plus_model_timeout_does_not_trip_outer_budget() -> None:
    import asyncio

    loop = asyncio.get_running_loop()
    transport: MemoryTransport

    def _slow_ping_no_model(data: bytes) -> bytes | None:
        if data == _MT_SYS_PING_REQ:
            loop.call_later(0.060, transport.feed_rx, _MT_SYS_PING_SRSP)
        return None

    transport = MemoryTransport(baudrate=115200, on_write=_slow_ping_no_model)
    async with transport:
        hit = await auto_probe(
            transport,
            probes=("znp",),
            bauds=(115200,),
            passive_timeout_s=0.0,
            probe_timeout_s=0.1,
        )
    assert hit is not None
    assert hit.probe == "znp"
    assert hit.backend == "sbl"


async def test_dispatch_edge_branches_sniff_timeout_and_baud_restore_errors(isolated_dispatch: None) -> None:
    import asyncio

    from flashio.errors import TransportError
    from flashio.transport import wire_tap

    _ = isolated_dispatch

    register_probe("solo_probe", lambda: _DummyProbe(name="solo_probe", backend_name=""))
    register_backend("solo_backend", _DummyBackend, default_probes=("solo_probe",))
    inferred = dispatch._infer_backend_name(AppInfo(protocol="solo_probe"), "solo_probe", ())
    assert inferred == "solo_backend"

    async with MemoryTransport(baudrate=115200) as tx_eof:
        tx_eof.feed_eof()
        assert await dispatch._passive_gecko_sniff(tx_eof, timeout_s=0.05, baudrate=115200) is None

    async with MemoryTransport(baudrate=115200) as tx_big:
        tx_big.feed_rx(b"A" * 9000 + b"\r\nGecko Bootloader v2.05.00\r\nBL > ")
        hit = await dispatch._passive_gecko_sniff(tx_big, timeout_s=0.1, baudrate=115200)
        assert hit is not None and hit.backend == "gecko"

    class _OsErrTransport(MemoryTransport):
        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            _ = (n, timeout)
            raise OSError("usb dropped")

    async with _OsErrTransport(baudrate=115200) as tx_oserr:
        with pytest.raises(TransportError, match="passive Gecko sniff"):
            await dispatch._passive_gecko_sniff(tx_oserr, timeout_s=0.05, baudrate=115200)

    wrapped_rfc = wire_tap(SerialTransport("rfc2217://127.0.0.1:2217"))
    assert dispatch._is_network_transport(wrapped_rfc) is True

    class _HungProbe(_DummyProbe):
        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            del transport
            await asyncio.sleep(5.0)
            return None

    register_probe("hung_probe", lambda: _HungProbe(name="hung_probe"))
    async with MemoryTransport(baudrate=115200) as tx_hung:
        assert (
            await auto_probe(
                tx_hung,
                probes=("hung_probe",),
                bauds=(115200,),
                passive_timeout_s=0.0,
                probe_timeout_s=0.01,
            )
            is None
        )

    class _FailRestoreTransport(MemoryTransport):
        def __init__(self, *, fail_read: bool) -> None:
            super().__init__(baudrate=57600)
            self._fail_read = fail_read

        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            if self._fail_read and self.baudrate == 460800:
                raise TransportError("primary read error")
            return await super().read(n, timeout=timeout)

        async def set_baudrate(self, baudrate: int) -> None:
            if baudrate == 57600 and self.baudrate != 57600:
                raise TransportError("restore failed")
            await super().set_baudrate(baudrate)

    async with _FailRestoreTransport(fail_read=False) as tx_miss_restore:
        with pytest.raises(TransportError, match="restore failed"):
            await auto_probe(
                tx_miss_restore,
                probes=("znp",),
                bauds=(460800,),
                passive_timeout_s=0.0,
                probe_timeout_s=0.01,
            )

    async with _FailRestoreTransport(fail_read=True) as tx_err_restore:
        with pytest.raises(TransportError, match="primary read error"):
            await auto_probe(
                tx_err_restore,
                probes=("znp",),
                bauds=(460800,),
                passive_timeout_s=0.0,
                probe_timeout_s=0.01,
            )
