# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async flashing and ZeroStack runtime-switching session orchestrators."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from wirespec.runtime import RuntimeMode

from flashio.backends.base import BackendRegistry
from flashio.errors import BootloaderEntryError, FlashWriteError, ProbeError
from flashio.events import AppInfo, FlashResult, ProbeResult, ProgressCallback, ProgressEvent, Stage
from flashio.firmware import FirmwareImage
from flashio.probes.base import ProbeRegistry
from flashio.reset.base import NoopResetStrategy, ResetStrategy
from flashio.transport.base import ByteTransport, SerialControl

__all__ = [
    "EntryMode",
    "FlashSession",
    "RuntimeSession",
]

EntryMode = Literal["auto", "bootloader_only", "hardware_only", "app_only"]


class FlashSession:
    """High-level async orchestrator wiring transports and reset strategies with protocol drivers."""

    def __init__(
        self,
        transport: ByteTransport,
        *,
        reset: ResetStrategy | None = None,
        probes: ProbeRegistry | None = None,
        backends: BackendRegistry | None = None,
    ) -> None:
        self.transport = transport
        self.reset: ResetStrategy = NoopResetStrategy() if reset is None else reset
        self.probes = ProbeRegistry.with_defaults() if probes is None else probes
        self.backends = BackendRegistry.with_defaults() if backends is None else backends

    async def probe_application(
        self,
        *,
        probe_names: Sequence[str] | None = None,
    ) -> AppInfo | None:
        """Probe the target with registered :class:`~flashio.probes.base.AppProbe` drivers."""
        candidates = [self.probes.get(name) for name in probe_names] if probe_names is not None else list(self.probes)
        for probe in candidates:
            if isinstance(self.transport, SerialControl) and probe.default_baudrates:
                for baud in probe.default_baudrates:
                    await self.transport.set_baudrate(baud)
                    await self.transport.clear_rx()
                    app = await probe.probe(self.transport)
                    if app is not None:
                        return app
            else:
                await self.transport.clear_rx()
                app = await probe.probe(self.transport)
                if app is not None:
                    return app
        return None

    async def _enter_via_app_probe(
        self,
        *,
        probe_names: Sequence[str] | None = None,
    ) -> ProbeResult:
        app = await self.probe_application(probe_names=probe_names)
        if app is None:
            raise BootloaderEntryError("No registered application probe matched the target")
        probe = self.probes.get(app.protocol)
        baud = await probe.enter_bootloader(self.transport)
        if baud is not None and isinstance(self.transport, SerialControl):
            await self.transport.set_baudrate(baud)
        return ProbeResult(app=app, entered_bootloader=True, bootloader_baudrate=baud)

    async def flash(
        self,
        image: FirmwareImage,
        *,
        backend: str,
        entry_mode: EntryMode = "auto",
        probe_names: Sequence[str] | None = None,
        force: bool = False,
        verify: bool = True,
        reset_after: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> FlashResult:
        """Run entry -> connect -> identify -> validate -> erase -> write -> verify -> reset."""
        try:
            driver = self.backends.get(backend)
        except KeyError as err:
            raise FlashWriteError(str(err)) from err

        def _emit(stage: Stage, current: int, total: int) -> None:
            if on_progress is not None:
                on_progress(ProgressEvent(stage=stage, current=current, total=total))

        probe_result: ProbeResult | None = None
        _emit(Stage.ENTRY, 0, 1)
        if entry_mode == "bootloader_only":
            pass
        elif entry_mode == "hardware_only":
            await self.reset.invoke(self.transport)
        elif entry_mode == "app_only":
            probe_result = await self._enter_via_app_probe(probe_names=probe_names)
        elif entry_mode == "auto":
            await self.reset.invoke(self.transport)
        else:
            raise ValueError(f"Unsupported entry_mode: {entry_mode!r}")
        _emit(Stage.ENTRY, 1, 1)

        _emit(Stage.CONNECT, 0, 1)
        try:
            await driver.connect(self.transport)
        except BootloaderEntryError:
            if entry_mode != "auto":
                raise
            probe_result = await self._enter_via_app_probe(probe_names=probe_names)
            await driver.connect(self.transport)
        _emit(Stage.CONNECT, 1, 1)

        _emit(Stage.IDENTIFY, 0, 1)
        target = await driver.identify(self.transport)
        _emit(Stage.IDENTIFY, 1, 1)

        _emit(Stage.VALIDATE, 0, 1)
        driver.validate(target, image, force=force)
        _emit(Stage.VALIDATE, 1, 1)

        _emit(Stage.ERASE, 0, 1)
        await driver.erase(self.transport, target, image)
        _emit(Stage.ERASE, 1, 1)

        def _write_progress(current: int, total: int) -> None:
            _emit(Stage.WRITE, current, total)

        await driver.write(
            self.transport,
            target,
            image,
            on_progress=_write_progress if on_progress is not None else None,
        )

        if verify:
            _emit(Stage.VERIFY, 0, 1)
            await driver.verify(self.transport, target, image)
            _emit(Stage.VERIFY, 1, 1)

        if reset_after:
            _emit(Stage.RESET, 0, 1)
            await driver.reset(self.transport, target)
            _emit(Stage.RESET, 1, 1)

        return FlashResult(
            target=target,
            bytes_written=image.size,
            verified=verify,
            probe=probe_result,
        )


class RuntimeSession:
    """Async orchestrator for ZeroStack runtime probing and mode switching (``wirespec.runtime``)."""

    def __init__(
        self,
        transport: ByteTransport,
        *,
        probes: ProbeRegistry | None = None,
        backends: BackendRegistry | None = None,
    ) -> None:
        self.transport = transport
        self.probes = ProbeRegistry.with_defaults() if probes is None else probes
        self.backends = BackendRegistry.with_defaults() if backends is None else backends

    async def probe(self, *, probe_names: Sequence[str] | None = None) -> AppInfo | None:
        """Probe the running runtime application on ``transport``."""
        flash_session = FlashSession(
            self.transport,
            probes=self.probes,
            backends=self.backends,
        )
        return await flash_session.probe_application(probe_names=probe_names)

    async def select_mode(self, mode: RuntimeMode) -> AppInfo:
        """Switch a ZeroStack device to ``mode`` via the ``wirespec.runtime`` protocol."""
        if not isinstance(mode, RuntimeMode):
            raise ProbeError(f"Expected wirespec.runtime.RuntimeMode, got {mode!r}")
        raise NotImplementedError("RuntimeSession.select_mode() is not yet implemented")
