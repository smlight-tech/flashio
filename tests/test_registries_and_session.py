# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for registries, SblBackend CPUID pre-probe, and flashing/runtime sessions."""

from __future__ import annotations

from collections.abc import Buffer
from types import TracebackType
from typing import Self

import pytest
from wirespec import FirmwareFormat, MemoryRegion, SiliconMemoryMap
from wirespec.sbl_f2 import ARM_CPUID_PARTNO_CM4, ARM_CPUID_PARTNO_CM33, CPU_SCB_CPUID_ADDR

from flashio import (
    AppInfo,
    BackendRegistry,
    BootloaderEntryError,
    ByteTransport,
    CallbackReset,
    FirmwareImage,
    FlashSession,
    ImageValidationError,
    MemoryTransport,
    ProbeRegistry,
    ProfileRegistry,
    ProgressEvent,
    RuntimeSession,
    SblBackend,
    Stage,
    TargetInfo,
    VerificationError,
)
from flashio.backends import WriteProgressCallback


class _DummyBackend:
    name = "dummy"

    def __init__(self, *, fail_verify: bool = False, fail_validate: bool = False) -> None:
        self.events: list[str] = []
        self.written = bytearray()
        self._fail_verify = fail_verify
        self._fail_validate = fail_validate

    async def connect(self, transport: ByteTransport) -> None:
        self.events.append("connect")
        await transport.write(b"SYNC")
        ack = await transport.read_exact(2, timeout=0.5)
        if ack != b"OK":
            raise BootloaderEntryError(f"Unexpected sync reply: {ack!r}")

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        self.events.append("identify")
        profile = SiliconMemoryMap(
            name="DUMMY_MCU",
            flash_size=65536,
            page_size=2048,
            regions=(MemoryRegion("flash", 0x00000000, 65536),),
        )
        return TargetInfo(
            backend=self.name,
            chip_name="DUMMY_MCU",
            flash_size=profile.flash_size,
            profile=profile,
            bootloader_version="1.0",
        )

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        self.events.append("validate")
        if self._fail_validate and not force:
            raise ImageValidationError("CCFG validation failed")

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: str = "full",
    ) -> None:
        del target, image, mode
        self.events.append("erase")
        await transport.write(b"ERASE")

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        self.events.append("write")
        payload = image.raw if image.sparse is None else b"".join(bytes(s.data) for s in image.sparse)
        total = len(payload)
        mid = total // 2
        for chunk in (payload[:mid], payload[mid:]):
            if chunk:
                await transport.write(chunk)
                self.written.extend(chunk)
                if on_progress is not None:
                    on_progress(len(self.written), total)

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        self.events.append("verify")
        if self._fail_verify:
            raise VerificationError("Simulated CRC mismatch")

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        self.events.append("reset")
        await transport.write(b"RESET")


class _DummyProbe:
    name = "dummy_app"
    default_baudrates = (115200, 460800)

    def __init__(self) -> None:
        self.probed_bauds: list[int] = []

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        assert isinstance(transport, MemoryTransport)
        self.probed_bauds.append(transport.baudrate)
        if transport.baudrate == 460800:
            return AppInfo(
                protocol=self.name,
                baudrate=460800,
                version="2.0.0",
                bootloader_backend="dummy",
            )
        return None

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        await transport.write(b"ENTER_BSL")
        return 115200


def test_registries_defaults_and_sbl_cpuid_helper() -> None:
    probes = ProbeRegistry.with_defaults(load_plugins=False)
    probe_names = probes.names()
    assert probe_names == ("zerostack", "ezsp", "znp", "spinel", "gecko_bootloader")
    with pytest.raises(ValueError, match="already registered"):
        probes.register(probes.get("ezsp"))
    with pytest.raises(KeyError, match="Unknown probe"):
        probes.get("nonexistent")

    backends = BackendRegistry.with_defaults(load_plugins=False)
    assert set(backends.names()) == {"sbl", "gecko", "esp"}
    with pytest.raises(ValueError, match="already registered"):
        backends.register(backends.get("sbl"))
    with pytest.raises(KeyError, match="Unknown backend"):
        backends.get("nonexistent")

    assert SblBackend.cpuid_addr == CPU_SCB_CPUID_ADDR == 0xE000ED00
    cm4 = SblBackend.decode_target_cpuid(0x410FC241)
    assert cm4.partno == ARM_CPUID_PARTNO_CM4
    assert cm4.is_m33 is False
    cm33 = SblBackend.decode_target_cpuid(0x410FD210)
    assert cm33.partno == ARM_CPUID_PARTNO_CM33
    assert cm33.is_m33 is True

    default_profiles = ProfileRegistry.with_defaults(load_plugins=False)
    assert "CC2652P" in default_profiles
    assert "CC2674P10" in default_profiles
    assert "EFR32MG24" in default_profiles
    assert "EFR32MG24_1024K" in default_profiles

    profiles = ProfileRegistry()
    profile = SiliconMemoryMap(
        name="TEST_SOC",
        flash_size=131072,
        page_size=4096,
        regions=(MemoryRegion("flash", 0, 131072),),
    )
    profiles.register(profile)
    assert "TEST_SOC" in profiles
    assert profiles.get("TEST_SOC") is profile
    with pytest.raises(ValueError, match="already registered"):
        profiles.register(profile)


async def test_flash_session_end_to_end_with_callback_reset() -> None:
    reset_called: list[str] = []

    async def invoke_hook(transport: ByteTransport) -> None:
        reset_called.append("entered")
        await transport.write(b"HOOK")

    backend = _DummyBackend()
    backends = BackendRegistry()
    backends.register(backend)

    ihex = b":04000000DEADBEEFC4\r\n:00000001FF\r\n"
    image = FirmwareImage.from_bytes(ihex)
    assert image.format == FirmwareFormat.IHEX
    assert image.size == 4

    progress: list[ProgressEvent] = []

    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session = FlashSession(
            transport,
            reset=CallbackReset(invoke_hook, name="lab_hook"),
            probes=ProbeRegistry(),
            backends=backends,
        )
        result = await session.flash(image, backend="dummy", on_progress=progress.append)

    assert reset_called == ["entered"]
    assert backend.events == ["connect", "identify", "validate", "erase", "write", "verify", "reset"]
    assert bytes(backend.written) == b"\xde\xad\xbe\xef"
    assert result.target.chip_name == "DUMMY_MCU"
    assert result.bytes_written == 4
    assert result.verified is True
    assert transport.tx_bytes() == b"HOOKSYNCERASE\xde\xad\xbe\xefRESET"

    stages = [ev.stage for ev in progress]
    assert stages[0] == Stage.ENTRY
    assert Stage.VALIDATE in stages
    assert Stage.WRITE in stages
    assert stages[-1] == Stage.RESET


async def test_flash_session_app_only_and_runtime_session() -> None:
    probe = _DummyProbe()
    probes = ProbeRegistry()
    probes.register(probe)

    backend = _DummyBackend()
    backends = BackendRegistry()
    backends.register(backend)
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04")

    async with MemoryTransport(baudrate=115200, on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        runtime = RuntimeSession(transport, probes=probes)
        found = await runtime.probe()
        assert found is not None
        assert found.protocol == "dummy_app"
        assert found.baudrate == 460800
        assert probe.probed_bauds == [115200, 460800]

        session = FlashSession(transport, probes=probes, backends=backends)
        result = await session.flash(image, backend="dummy", entry_mode="app_only")
        assert result.probe is not None
        assert result.probe.entered_bootloader is True
        assert result.probe.bootloader_baudrate == 115200
        assert transport.baudrate == 115200


async def test_flash_session_validation_stops_before_erase_and_error_propagation() -> None:
    async def failing_hook(_transport: ByteTransport) -> None:
        raise RuntimeError("relay offline")

    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04")

    # Pre-flight validation failure must prevent erase()
    val_backend = _DummyBackend(fail_validate=True)
    val_backends = BackendRegistry()
    val_backends.register(val_backend)
    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session_val = FlashSession(transport, probes=ProbeRegistry(), backends=val_backends)
        with pytest.raises(ImageValidationError, match="CCFG"):
            await session_val.flash(image, backend="dummy", entry_mode="bootloader_only")
        assert "erase" not in val_backend.events

    # Reset hook and verification errors propagate cleanly
    err_backends = BackendRegistry()
    err_backends.register(_DummyBackend(fail_verify=True))
    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session_entry_err = FlashSession(
            transport,
            reset=CallbackReset(failing_hook),
            probes=ProbeRegistry(),
            backends=err_backends,
        )
        with pytest.raises(BootloaderEntryError, match="relay offline"):
            await session_entry_err.flash(image, backend="dummy", entry_mode="hardware_only")

        session_verify_err = FlashSession(transport, probes=ProbeRegistry(), backends=err_backends)
        with pytest.raises(VerificationError, match="CRC mismatch"):
            await session_verify_err.flash(image, backend="dummy", entry_mode="bootloader_only")


async def test_flash_session_auto_fallback_to_app_probe_and_byte_transport_probing() -> None:
    """Cover entry_mode='auto' fallback to app probe and non-SerialControl probing."""
    in_bootloader = False
    reset_calls: list[str] = []

    async def ineffective_reset(transport: ByteTransport) -> None:
        reset_calls.append("reset")
        await transport.write(b"HW_RESET")

    def on_write(tx: bytes) -> bytes | None:
        nonlocal in_bootloader
        if tx == b"ENTER_BSL":
            in_bootloader = True
            return None
        if tx == b"SYNC":
            return b"OK" if in_bootloader else b"NO"
        return None

    probe = _DummyProbe()
    probes = ProbeRegistry()
    probes.register(probe)

    backend = _DummyBackend()
    backends = BackendRegistry()
    backends.register(backend)
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04")

    async with MemoryTransport(baudrate=115200, on_write=on_write) as transport:
        session = FlashSession(
            transport,
            reset=CallbackReset(ineffective_reset),
            probes=probes,
            backends=backends,
        )
        result = await session.flash(image, backend="dummy", entry_mode="auto")

    assert reset_calls == ["reset"]
    assert backend.events == ["connect", "connect", "identify", "validate", "erase", "write", "verify", "reset"]
    assert result.probe is not None
    assert result.probe.entered_bootloader is True
    assert result.probe.bootloader_baudrate == 115200
    assert result.verified is True

    # Non-SerialControl ByteTransport probing (e.g. TcpTransport-like fixed-baud bridge).
    class _ByteOnlyTransport:
        def __init__(self, inner: MemoryTransport) -> None:
            self._inner = inner

        async def open(self) -> None:
            await self._inner.open()

        async def close(self, *, clear_lines: bool = True) -> None:
            await self._inner.close(clear_lines=clear_lines)

        async def read(self, n: int = -1, *, timeout: float | None = None) -> bytes:
            return await self._inner.read(n, timeout=timeout)

        async def read_exact(self, n: int, *, timeout: float | None = None) -> bytes:
            return await self._inner.read_exact(n, timeout=timeout)

        async def write(self, data: Buffer) -> None:
            await self._inner.write(data)

        async def drain(self) -> None:
            await self._inner.drain()

        async def clear_rx(self) -> None:
            await self._inner.clear_rx()

        async def __aenter__(self) -> Self:
            await self.open()
            return self

        async def __aexit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> None:
            await self.close()

    class _FixedBaudProbe:
        name = "fixed_app"
        default_baudrates = (115200, 460800)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            await transport.write(b"PING")
            reply = await transport.read_exact(4, timeout=0.2)
            if reply == b"PONG":
                return AppInfo(protocol=self.name, version="1.0")
            return None

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            return None

    fixed_probes = ProbeRegistry()
    fixed_probes.register(_FixedBaudProbe())

    async with MemoryTransport(on_write=lambda tx: b"PONG" if tx == b"PING" else None) as inner:
        byte_only = _ByteOnlyTransport(inner)
        fs = FlashSession(byte_only, probes=fixed_probes, backends=backends)
        app = await fs.probe_application()
        assert app is not None
        assert app.protocol == "fixed_app"

        rt = RuntimeSession(byte_only, probes=fixed_probes)
        rt_app = await rt.probe()
        assert rt_app is not None
        assert rt_app.protocol == "fixed_app"
        assert inner.baudrate_history == []


async def test_flash_session_profile_wiring_alias_mismatch_and_recovery_reset() -> None:
    from flashio import TransportError

    # 1. Mismatched bootloader_backend is rejected BEFORE calling enter_bootloader().
    entered: list[str] = []

    class _MismatchProbe:
        name = "ezsp"
        default_baudrates = (115200,)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            del transport
            return AppInfo(protocol="ezsp", bootloader_backend="gecko")

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            entered.append("called")
            return 115200

    probes = ProbeRegistry()
    probes.register(_MismatchProbe(), name="aliased_probe")
    backends = BackendRegistry()
    backends.register(_DummyBackend())
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04")

    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session = FlashSession(transport, probes=probes, backends=backends)
        with pytest.raises(BootloaderEntryError, match="expects bootloader backend 'gecko', not 'dummy'"):
            await session.flash(image, backend="dummy", entry_mode="app_only")
    assert entered == []

    # 2. Aliased probe with matching backend succeeds without KeyError on app.protocol.
    alias_probes = ProbeRegistry()
    alias_probes.register(_DummyProbe(), name="custom_alias")
    async with MemoryTransport(baudrate=115200, on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session = FlashSession(transport, probes=alias_probes, backends=backends)
        res = await session.flash(image, backend="dummy", entry_mode="app_only")
        assert res.probe is not None
        assert res.probe.entered_bootloader is True

    # 3. ProfileRegistry wiring merges string profile onto target.profile=None and rejects conflicts.
    class _NoProfileBackend(_DummyBackend):
        def __init__(self, *, fail_validate: bool = False, fail_reset: bool = False) -> None:
            super().__init__(fail_validate=fail_validate)
            self.validated_target: TargetInfo | None = None
            self._fail_reset = fail_reset

        async def identify(self, transport: ByteTransport) -> TargetInfo:
            self.events.append("identify")
            return TargetInfo(backend=self.name, chip_name="EFR32", flash_size=0, profile=None)

        def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
            self.validated_target = target
            super().validate(target, image, force=force)

        async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
            self.events.append("reset")
            if self._fail_reset:
                raise TransportError("reset link dropped")
            await transport.write(b"RESET")

    np_backend = _NoProfileBackend()
    np_backends = BackendRegistry()
    np_backends.register(np_backend)
    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session = FlashSession(transport, probes=ProbeRegistry(), backends=np_backends)
        res = await session.flash(image, backend="dummy", entry_mode="bootloader_only", profile="EFR32MG24")
        assert res.target.profile is not None
        assert res.target.profile.name == "EFR32MG24_1024K"
        assert np_backend.validated_target is not None
        assert np_backend.validated_target.profile == res.target.profile

        with pytest.raises(ImageValidationError, match="Unknown silicon profile"):
            await session.flash(image, backend="dummy", entry_mode="bootloader_only", profile="NO_SUCH_CHIP")

    # Conflict between identified target.profile and requested profile raises ImageValidationError and resets.
    conflict_backend = _DummyBackend()
    conflict_backends = BackendRegistry()
    conflict_backends.register(conflict_backend)
    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session = FlashSession(transport, probes=ProbeRegistry(), backends=conflict_backends)
        with pytest.raises(ImageValidationError, match="does not match requested profile"):
            await session.flash(image, backend="dummy", entry_mode="bootloader_only", profile="CC2652P")
    assert "erase" not in conflict_backend.events
    assert "reset" in conflict_backend.events

    # 4. Post-entry ImageValidationError triggers best-effort reset() and preserves ImageValidationError
    # even when reset() raises TransportError; reset_after=False skips reset().
    fail_val_backend = _NoProfileBackend(fail_validate=True, fail_reset=True)
    fail_val_backends = BackendRegistry()
    fail_val_backends.register(fail_val_backend)
    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session = FlashSession(transport, probes=ProbeRegistry(), backends=fail_val_backends)
        with pytest.raises(ImageValidationError, match="CCFG"):
            await session.flash(image, backend="dummy", entry_mode="bootloader_only", reset_after=True)
    assert fail_val_backend.events == ["connect", "identify", "validate", "reset"]

    no_reset_backend = _NoProfileBackend(fail_validate=True)
    no_reset_backends = BackendRegistry()
    no_reset_backends.register(no_reset_backend)
    async with MemoryTransport(on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        session = FlashSession(transport, probes=ProbeRegistry(), backends=no_reset_backends)
        with pytest.raises(ImageValidationError, match="CCFG"):
            await session.flash(image, backend="dummy", entry_mode="bootloader_only", reset_after=False)
    assert no_reset_backend.events == ["connect", "identify", "validate"]

    # 5. Pre-entry validate_image() rejects invalid format BEFORE Stage.ENTRY (reset hook never runs).
    reset_invoked: list[str] = []

    async def _track_reset(_transport: ByteTransport) -> None:
        reset_invoked.append("invoked")

    gbl_like = FirmwareImage.from_bytes(b"\xeb\x17\xa6\x03" + b"\x00" * 16, format=FirmwareFormat.GBL3)
    async with MemoryTransport() as transport:
        session = FlashSession(
            transport,
            reset=CallbackReset(_track_reset),
            probes=ProbeRegistry(),
            backends=BackendRegistry.with_defaults(load_plugins=False),
        )
        with pytest.raises(ImageValidationError, match="Intel HEX or raw binary"):
            await session.flash(gbl_like, backend="sbl", entry_mode="hardware_only")
    assert reset_invoked == []


async def test_registries_entry_points_len_immutability_and_sweep_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import MappingProxyType, SimpleNamespace

    from wirespec.efr32 import EFR32MG24

    from flashio import GpioPattern, ProfileRegistry, RxBuffer

    # 1. Uniform len(), load_entry_points() with class + factory + invalid protocol rejection
    b_reg = BackendRegistry.with_defaults(load_plugins=False)
    p_reg = ProbeRegistry.with_defaults(load_plugins=False)
    prof_reg = ProfileRegistry.with_defaults(load_plugins=False)
    assert len(b_reg) >= 2
    assert len(p_reg) >= 5
    assert len(prof_reg) >= 5

    fake_eps = {
        "flashio.backends": [SimpleNamespace(name="ep_dummy", load=lambda: _DummyBackend)],
        "flashio.probes": [SimpleNamespace(name="ep_probe", load=lambda: lambda: _DummyProbe())],
        "flashio.profiles": [SimpleNamespace(name="ep_prof", load=lambda: EFR32MG24)],
        "flashio.bad": [SimpleNamespace(name="bad_ep", load=lambda: object())],
    }
    monkeypatch.setattr("flashio._registry.entry_points", lambda *, group: fake_eps.get(group, []))

    assert b_reg.load_entry_points() == 1
    assert "ep_dummy" in b_reg
    assert p_reg.load_entry_points() == 1
    assert "ep_probe" in p_reg
    assert prof_reg.load_entry_points() == 1
    assert "ep_prof" in prof_reg
    with pytest.raises(TypeError, match="does not conform"):
        b_reg.load_entry_points(group="flashio.bad")

    # 2. entry_mode validated BEFORE Stage.ENTRY, and auto mode falls back when reset.invoke() fails
    from typing import cast

    from flashio import EntryMode

    events: list[Stage] = []
    async with MemoryTransport(baudrate=115200, on_write=lambda tx: b"OK" if tx == b"SYNC" else None) as transport:
        bad_session = FlashSession(transport, probes=p_reg, backends=b_reg)
        with pytest.raises(ValueError, match="Unsupported entry_mode"):
            await bad_session.flash(
                FirmwareImage.from_bytes(b"\x01\x02"),
                backend="ep_dummy",
                entry_mode=cast(EntryMode, "invalid"),
                on_progress=lambda ev: events.append(ev.stage),
            )
        assert events == []

        async def _failing_reset(t: ByteTransport) -> None:
            del t
            raise BootloaderEntryError("no DTR/RTS")

        fallback_probes = ProbeRegistry()
        fallback_probes.register(_DummyProbe())
        fallback_backends = BackendRegistry()
        fallback_backends.register(_DummyBackend())
        auto_session = FlashSession(
            transport,
            reset=CallbackReset(_failing_reset),
            probes=fallback_probes,
            backends=fallback_backends,
        )
        res = await auto_session.flash(FirmwareImage.from_bytes(b"\x01\x02"), backend="dummy", entry_mode="auto")
        assert res.probe is not None
        assert res.probe.entered_bootloader is True

    # 3. Baudrate sweep restores initial baudrate on miss
    miss_probes = ProbeRegistry()

    class _NeverMatchProbe:
        name = "never"
        default_baudrates = (460800, 115200)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            del transport
            return None

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            return None

    miss_probes.register(_NeverMatchProbe())
    async with MemoryTransport(baudrate=57600) as transport:
        rt = RuntimeSession(transport, probes=miss_probes)
        assert await rt.probe() is None
        assert transport.baudrate == 57600

    # 4. Immutability of AppInfo.metadata, TargetInfo.metadata, and GpioPattern.pins
    app = AppInfo(protocol="ezsp", metadata={"k": "v"})
    target = TargetInfo(backend="sbl", chip_name="CC2652P", flash_size=1024, metadata={"k": "v"})
    pat = GpioPattern(pins={1: True})
    assert isinstance(app.metadata, MappingProxyType)
    assert isinstance(target.metadata, MappingProxyType)
    assert isinstance(pat.pins, MappingProxyType)

    # 5. Bounded RxBuffer capping and lazy compaction
    rx = RxBuffer(max_bytes=8)
    rx.feed_data(b"0123456789")
    assert len(rx) == 8
    assert await rx.read(8) == b"23456789"


async def test_probe_sweep_timeout_validation_and_baud_restore_error_suppression() -> None:
    import asyncio

    from flashio import TransportError
    from flashio.probes._sweep import probe_with_sweep

    probes = ProbeRegistry()
    probes.register(_DummyProbe())

    async with MemoryTransport(baudrate=115200) as transport:
        for bad_timeout in (0.0, -1.0, float("nan"), float("inf"), True):
            with pytest.raises(ValueError, match="timeout"):
                await probe_with_sweep(transport, probes, timeout=bad_timeout)

    # Secondary baud-restore TransportError/OSError must not clobber disconnect TransportError or CancelledError.
    class _RestoreFailingTransport(MemoryTransport):
        def __init__(self, *, initial_baud: int, restore_exc: Exception) -> None:
            super().__init__(baudrate=initial_baud)
            self._initial_baud = initial_baud
            self._restore_exc = restore_exc
            self.restore_attempted = False

        async def set_baudrate(self, baudrate: int) -> None:
            if baudrate == self._initial_baud and self.baudrate != self._initial_baud:
                self.restore_attempted = True
                raise self._restore_exc
            await super().set_baudrate(baudrate)

    class _DisconnectAtHighBaudProbe:
        name = "disconnect_probe"
        default_baudrates = (460800,)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            assert isinstance(transport, MemoryTransport)
            if transport.baudrate == 460800:
                raise TransportError("USB device unplugged")
            return None

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            return None

    class _CancelAtHighBaudProbe:
        name = "cancel_probe"
        default_baudrates = (460800,)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            assert isinstance(transport, MemoryTransport)
            if transport.baudrate == 460800:
                raise asyncio.CancelledError()
            return None

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            return None

    disconnect_reg = ProbeRegistry()
    disconnect_reg.register(_DisconnectAtHighBaudProbe())
    async with _RestoreFailingTransport(
        initial_baud=115200,
        restore_exc=TransportError("cannot restore baud on dead port"),
    ) as tx_disconnect:
        with pytest.raises(TransportError, match="USB device unplugged"):
            await probe_with_sweep(tx_disconnect, disconnect_reg)
        assert tx_disconnect.restore_attempted is True

    cancel_reg = ProbeRegistry()
    cancel_reg.register(_CancelAtHighBaudProbe())
    async with _RestoreFailingTransport(
        initial_baud=115200,
        restore_exc=OSError("ENODEV during baud restore"),
    ) as tx_cancel:
        with pytest.raises(asyncio.CancelledError):
            await probe_with_sweep(tx_cancel, cancel_reg)
        assert tx_cancel.restore_attempted is True


async def test_flash_session_auto_mode_does_not_repeat_app_probe_sweep() -> None:
    """When reset.invoke() fails and driver.connect() also fails in auto mode, sweep only once."""

    class _CountingProbe(_DummyProbe):
        def __init__(self) -> None:
            super().__init__()
            self.enter_calls = 0

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            self.enter_calls += 1
            return await super().enter_bootloader(transport)

    async def _failing_reset(transport: ByteTransport) -> None:
        del transport
        raise BootloaderEntryError("hardware reset unavailable")

    probe = _CountingProbe()
    probes = ProbeRegistry()
    probes.register(probe)

    backend = _DummyBackend()
    backends = BackendRegistry()
    backends.register(backend)
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04")

    # SYNC always replies NO so driver.connect() raises BootloaderEntryError even after app probe entry.
    async with MemoryTransport(baudrate=115200, on_write=lambda tx: b"NO" if tx == b"SYNC" else None) as transport:
        session = FlashSession(
            transport,
            reset=CallbackReset(_failing_reset),
            probes=probes,
            backends=backends,
        )
        with pytest.raises(BootloaderEntryError, match="Unexpected sync reply"):
            await session.flash(image, backend="dummy", entry_mode="auto")

    assert probe.enter_calls == 1
    assert probe.probed_bauds == [115200, 460800]
    assert backend.events == ["connect"]


async def test_probe_sweep_isolates_probe_timeout_and_enforces_deadline() -> None:
    import asyncio

    from flashio.probes._sweep import probe_with_sweep

    class _LeakyTimeoutProbe:
        name = "leaky_timeout"
        default_baudrates = (115200, 460800)

        def __init__(self) -> None:
            self.probed_bauds: list[int] = []

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            assert isinstance(transport, MemoryTransport)
            self.probed_bauds.append(transport.baudrate)
            raise TimeoutError("individual probe timed out")

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            return None

    class _GoodProbe:
        name = "good_app"
        default_baudrates = (115200,)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            del transport
            return AppInfo(protocol=self.name, version="1.0.0", bootloader_backend="dummy")

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            return 115200

    for sweep_timeout in (None, 5.0):
        leaky = _LeakyTimeoutProbe()
        good = _GoodProbe()
        probes = ProbeRegistry()
        probes.register(leaky)
        probes.register(good)

        async with MemoryTransport(baudrate=115200) as transport:
            matched = await probe_with_sweep(transport, probes, timeout=sweep_timeout)
            assert matched is not None
            matched_probe, app_info = matched
            assert matched_probe is good
            assert app_info.protocol == "good_app"
            assert app_info.baudrate == 115200
            assert leaky.probed_bauds == [115200, 460800]

    # Real sweep deadline expires on a slow probe, returns None, and restores initial baudrate.
    class _SlowProbe:
        name = "slow_probe"
        default_baudrates = (460800,)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            assert isinstance(transport, MemoryTransport)
            if transport.baudrate == 460800:
                await asyncio.sleep(1.0)
            return None

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            return None

    slow_probes = ProbeRegistry()
    slow_probes.register(_SlowProbe())
    async with MemoryTransport(baudrate=57600) as transport:
        matched = await probe_with_sweep(transport, slow_probes, timeout=0.05)
        assert matched is None
        assert transport.baudrate == 57600


@pytest.mark.parametrize("fallback_kind", ["no_probe_match", "transport_error"])
async def test_flash_session_auto_mode_preserves_hw_reset_error_as_cause(fallback_kind: str) -> None:
    from flashio import TransportError

    async def _failing_hw_reset(_transport: ByteTransport) -> None:
        raise BootloaderEntryError("HTTP 401 authentication failed")

    class _TransportFailingProbe:
        name = "failing_probe"
        default_baudrates = (115200,)

        async def probe(self, transport: ByteTransport) -> AppInfo | None:
            del transport
            raise TransportError("TCP socket reset during fallback probe")

        async def enter_bootloader(self, transport: ByteTransport) -> int | None:
            del transport
            return None

    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04")
    backends = BackendRegistry()
    backends.register(_DummyBackend())
    probes = ProbeRegistry()
    if fallback_kind == "transport_error":
        probes.register(_TransportFailingProbe())

    async with MemoryTransport() as transport:
        session = FlashSession(
            transport,
            reset=CallbackReset(_failing_hw_reset),
            probes=probes,
            backends=backends,
        )
        with pytest.raises(BootloaderEntryError, match="HTTP 401 authentication failed") as exc_info:
            await session.flash(image, backend="dummy", entry_mode="auto")

    cause = exc_info.value.__cause__
    assert isinstance(cause, BootloaderEntryError)
    assert "HTTP 401 authentication failed" in str(cause)


async def test_flash_session_multi_strategy_connect_fallback() -> None:
    """When first reset strategy's connect() fails with BootloaderEntryError, try next strategy."""
    calls: list[str] = []

    async def _first_reset(_t: ByteTransport) -> None:
        calls.append("reset1")

    async def _second_reset(_t: ByteTransport) -> None:
        calls.append("reset2")

    def _sync_on_second(tx: bytes) -> bytes | None:
        if tx == b"SYNC":
            return b"OK" if "reset2" in calls else b"NO"
        return None

    backends = BackendRegistry()
    backends.register(_DummyBackend())
    image = FirmwareImage.from_bytes(b"\x01\x02\x03\x04")

    async with MemoryTransport(on_write=_sync_on_second) as transport:
        session = FlashSession(
            transport,
            reset=(CallbackReset(_first_reset), CallbackReset(_second_reset)),
            probes=ProbeRegistry(),
            backends=backends,
        )
        res = await session.flash(image, backend="dummy", entry_mode="hardware_only")

    assert calls == ["reset1", "reset2"]
    assert res.verified is True
