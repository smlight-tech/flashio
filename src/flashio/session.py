# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async flashing and ZeroStack runtime-switching session orchestrators."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal, Protocol, runtime_checkable

from wirespec import SiliconProfile

from flashio.backends.base import BackendRegistry, EraseMode
from flashio.errors import (
    BootloaderEntryError,
    FlasherError,
    FlashWriteError,
    ImageValidationError,
    TransportError,
)
from flashio.events import AppInfo, FlashResult, ProbeResult, ProgressCallback, ProgressEvent, Stage
from flashio.firmware import FirmwareImage
from flashio.probes._sweep import probe_with_sweep
from flashio.probes.base import AppProbe, ProbeRegistry
from flashio.profiles import ProfileRegistry
from flashio.reset.base import NoopResetStrategy, ResetStrategy
from flashio.transport.base import ByteTransport, SerialControl
from flashio.transport.tcp import unwrap_tcp_transport

__all__ = [
    "EntryMode",
    "EraseMode",
    "FlashSession",
]

EntryMode = Literal["auto", "bootloader_only", "hardware_only", "app_only"]
_VALID_ENTRY_MODES: frozenset[str] = frozenset({"auto", "bootloader_only", "hardware_only", "app_only"})
_VALID_ERASE_MODES: frozenset[str] = frozenset({"full", "image"})
_LOGGER = logging.getLogger("flashio.session")


@runtime_checkable
class _PreEntryValidator(Protocol):
    def validate_image(self, image: FirmwareImage) -> None: ...


class FlashSession:
    """High-level async orchestrator wiring transports and reset strategies with protocol drivers."""

    def __init__(
        self,
        transport: ByteTransport,
        *,
        reset: ResetStrategy | None = None,
        probes: ProbeRegistry | None = None,
        backends: BackendRegistry | None = None,
        profiles: ProfileRegistry | None = None,
    ) -> None:
        self.transport = transport
        self.reset: ResetStrategy = NoopResetStrategy() if reset is None else reset
        self.probes = ProbeRegistry.with_defaults() if probes is None else probes
        self.backends = BackendRegistry.with_defaults() if backends is None else backends
        self.profiles = ProfileRegistry.with_defaults() if profiles is None else profiles

    async def _probe_with_driver(
        self,
        *,
        probe_names: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> tuple[AppProbe, AppInfo] | None:
        return await probe_with_sweep(
            self.transport,
            self.probes,
            probe_names=probe_names,
            timeout=timeout,
        )

    async def probe_application(
        self,
        *,
        probe_names: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> AppInfo | None:
        """Probe the target with registered :class:`~flashio.probes.base.AppProbe` drivers."""
        matched = await self._probe_with_driver(probe_names=probe_names, timeout=timeout)
        return None if matched is None else matched[1]

    async def _enter_via_app_probe(
        self,
        *,
        driver_name: str,
        probe_names: Sequence[str] | None = None,
    ) -> ProbeResult:
        matched = await self._probe_with_driver(probe_names=probe_names)
        if matched is None:
            raise BootloaderEntryError("No registered application probe matched the target")
        probe, app = matched
        if app.bootloader_backend is not None and app.bootloader_backend != driver_name:
            raise BootloaderEntryError(
                f"Probed application {app.protocol!r} expects bootloader backend "
                f"{app.bootloader_backend!r}, not {driver_name!r}"
            )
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
        profile: SiliconProfile | str | None = None,
        erase: EraseMode = "full",
        force: bool = False,
        verify: bool = True,
        reset_after: bool = True,
        on_progress: ProgressCallback | None = None,
    ) -> FlashResult:
        """Run entry -> connect -> identify -> validate -> erase -> write -> verify -> reset."""
        if entry_mode not in _VALID_ENTRY_MODES:
            raise ValueError(f"Unsupported entry_mode: {entry_mode!r}")
        if erase not in _VALID_ERASE_MODES:
            raise ValueError(f"Unsupported erase mode: {erase!r}")

        try:
            driver = self.backends.get(backend)
        except KeyError as err:
            raise FlashWriteError(str(err)) from err

        resolved_profile: SiliconProfile | None
        if isinstance(profile, str):
            try:
                resolved_profile = self.profiles.get(profile)
            except KeyError as err:
                raise ImageValidationError(str(err)) from err
        else:
            resolved_profile = profile

        if isinstance(driver, _PreEntryValidator):
            driver.validate_image(image)

        def _emit(stage: Stage, current: int, total: int) -> None:
            _LOGGER.debug("Stage %s: %d/%d", stage.value, current, total)
            if on_progress is not None:
                on_progress(ProgressEvent(stage=stage, current=current, total=total))

        probe_result: ProbeResult | None = None
        _emit(Stage.ENTRY, 0, 1)
        if entry_mode == "bootloader_only":
            pass
        elif entry_mode == "hardware_only":
            await self.reset.invoke(self.transport)
        elif entry_mode == "app_only":
            probe_result = await self._enter_via_app_probe(
                driver_name=driver.name,
                probe_names=probe_names,
            )
        else:
            try:
                await self.reset.invoke(self.transport)
            except BootloaderEntryError:
                _LOGGER.debug("Hardware reset failed in auto mode; falling back to app probe")
                probe_result = await self._enter_via_app_probe(
                    driver_name=driver.name,
                    probe_names=probe_names,
                )
        _emit(Stage.ENTRY, 1, 1)

        _emit(Stage.CONNECT, 0, 1)
        tcp_inner = unwrap_tcp_transport(self.transport)
        if tcp_inner is not None and not tcp_inner.is_connected:
            await tcp_inner.reconnect()
        try:
            await driver.connect(self.transport)
        except (BootloaderEntryError, TransportError) as first_err:
            if tcp_inner is not None and not tcp_inner.is_connected:
                await tcp_inner.reconnect()
                try:
                    await driver.connect(self.transport)
                except BootloaderEntryError:
                    if entry_mode != "auto" or probe_result is not None:
                        raise
                    probe_result = await self._enter_via_app_probe(
                        driver_name=driver.name,
                        probe_names=probe_names,
                    )
                    await driver.connect(self.transport)
            elif isinstance(first_err, BootloaderEntryError):
                if entry_mode != "auto" or probe_result is not None:
                    raise
                probe_result = await self._enter_via_app_probe(
                    driver_name=driver.name,
                    probe_names=probe_names,
                )
                await driver.connect(self.transport)
            else:
                raise
        _emit(Stage.CONNECT, 1, 1)

        _emit(Stage.IDENTIFY, 0, 1)
        target = await driver.identify(self.transport)
        _emit(Stage.IDENTIFY, 1, 1)

        _emit(Stage.VALIDATE, 0, 1)
        try:
            if resolved_profile is not None:
                if target.profile is None:
                    target = replace(target, profile=resolved_profile)
                elif target.profile != resolved_profile:
                    raise ImageValidationError(
                        f"Identified target profile {target.profile.name!r} does not match "
                        f"requested profile {resolved_profile.name!r}"
                    )
            driver.validate(target, image, force=force)
        except ImageValidationError:
            if reset_after:
                with contextlib.suppress(FlasherError, OSError):
                    await driver.reset(self.transport, target)
            raise
        _emit(Stage.VALIDATE, 1, 1)

        _emit(Stage.ERASE, 0, 1)
        await driver.erase(self.transport, target, image, mode=erase)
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
