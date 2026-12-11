# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for registries, TiSblBackend CPUID pre-probe, and flashing/runtime sessions."""

from __future__ import annotations

import pytest
from wirespec import FirmwareFormat, MemoryRegion, SiliconMemoryMap
from wirespec.sbl_f2 import ARM_CPUID_PARTNO_CM4, ARM_CPUID_PARTNO_CM33, CPU_SCB_CPUID_ADDR

from flashio import (
    AppInfo,
    BackendRegistry,
    BootloaderEntryError,
    ByteTransport,
    CallbackResetStrategy,
    FirmwareImage,
    FlashSession,
    ImageValidationError,
    MemoryTransport,
    ProbeRegistry,
    ProfileRegistry,
    ProgressEvent,
    RuntimeSession,
    Stage,
    TargetInfo,
    TiSblBackend,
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

    async def erase(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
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


def test_registries_defaults_and_ti_sbl_cpuid_helper() -> None:
    probes = ProbeRegistry.with_defaults(load_plugins=False)
    assert set(probes.names()) == {"ezsp", "znp", "spinel", "zerostack"}
    with pytest.raises(ValueError, match="already registered"):
        probes.register(probes.get("ezsp"))
    with pytest.raises(KeyError, match="Unknown probe"):
        probes.get("nonexistent")

    backends = BackendRegistry.with_defaults(load_plugins=False)
    assert set(backends.names()) == {"ti_sbl", "gecko", "mcumgr"}
    with pytest.raises(ValueError, match="already registered"):
        backends.register(backends.get("ti_sbl"))
    with pytest.raises(KeyError, match="Unknown backend"):
        backends.get("nonexistent")

    assert TiSblBackend.cpuid_addr == CPU_SCB_CPUID_ADDR == 0xE000ED00
    cm4 = TiSblBackend.decode_target_cpuid(0x410FC241)
    assert cm4.partno == ARM_CPUID_PARTNO_CM4
    assert cm4.is_m33 is False
    cm33 = TiSblBackend.decode_target_cpuid(0x410FD210)
    assert cm33.partno == ARM_CPUID_PARTNO_CM33
    assert cm33.is_m33 is True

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
            reset=CallbackResetStrategy(invoke_hook, name="lab_hook"),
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
        runtime = RuntimeSession(transport, probes=probes, backends=backends)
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
            reset=CallbackResetStrategy(failing_hook),
            probes=ProbeRegistry(),
            backends=err_backends,
        )
        with pytest.raises(BootloaderEntryError, match="relay offline"):
            await session_entry_err.flash(image, backend="dummy", entry_mode="hardware_only")

        session_verify_err = FlashSession(transport, probes=ProbeRegistry(), backends=err_backends)
        with pytest.raises(VerificationError, match="CRC mismatch"):
            await session_verify_err.flash(image, backend="dummy", entry_mode="bootloader_only")
