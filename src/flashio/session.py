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

from flashio.backends.base import BackendRegistry, BootloaderBackend, EraseMode
from flashio.errors import (
    BootloaderEntryError,
    FlasherError,
    FlashWriteError,
    ImageValidationError,
    TransportError,
)
from flashio.events import AppInfo, FlashResult, ProbeResult, ProgressCallback, ProgressEvent, Stage, TargetInfo
from flashio.firmware import FirmwareImage
from flashio.probes._sweep import probe_with_sweep
from flashio.probes.base import AppProbe, ProbeRegistry
from flashio.profiles import ProfileRegistry
from flashio.reset.base import FallbackReset, NoopReset, ResetStrategy
from flashio.transport.base import ByteTransport, SerialControl
from flashio.transport.serial import high_resolution_timer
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
        reset: ResetStrategy | Sequence[ResetStrategy] | None = None,
        probes: ProbeRegistry | None = None,
        backends: BackendRegistry | None = None,
        profiles: ProfileRegistry | None = None,
    ) -> None:
        self.transport = transport
        if reset is None:
            noop = NoopReset()
            self.reset: ResetStrategy = noop
            self._reset_strategies: tuple[ResetStrategy, ...] = (noop,)
        elif isinstance(reset, FallbackReset):
            self.reset = reset
            self._reset_strategies = reset.strategies
        elif isinstance(reset, Sequence):
            if not reset:
                raise ValueError("reset sequence must not be empty")
            resolved_resets = tuple(reset)
            self.reset = resolved_resets[0] if len(resolved_resets) == 1 else FallbackReset(resolved_resets)
            self._reset_strategies = resolved_resets
        else:
            self.reset = reset
            self._reset_strategies = (reset,)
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

    async def _connect_with_tcp_retry(self, driver: BootloaderBackend) -> None:
        tcp_inner = unwrap_tcp_transport(self.transport)
        if tcp_inner is not None and not tcp_inner.is_connected:
            await tcp_inner.reconnect()
        try:
            await driver.connect(self.transport)
        except (BootloaderEntryError, TransportError):
            if tcp_inner is not None and not tcp_inner.is_connected:
                await tcp_inner.reconnect()
                await driver.connect(self.transport)
            else:
                raise

    def _resolve_driver(self, backend: str) -> BootloaderBackend:
        try:
            return self.backends.get(backend)
        except KeyError as err:
            raise FlashWriteError(str(err)) from err

    def _resolve_profile(self, profile: SiliconProfile | str | None) -> SiliconProfile | None:
        if isinstance(profile, str):
            try:
                return self.profiles.get(profile)
            except KeyError as err:
                raise ImageValidationError(str(err)) from err
        return profile

    async def _enter_and_identify(
        self,
        driver: BootloaderBackend,
        *,
        entry_mode: EntryMode,
        probe_names: Sequence[str] | None,
        resolved_profile: SiliconProfile | None,
        on_progress: ProgressCallback | None,
    ) -> tuple[TargetInfo, ProbeResult | None]:
        def _emit(stage: Stage, current: int, total: int) -> None:
            _LOGGER.debug("Stage %s: %d/%d", stage.value, current, total)
            if on_progress is not None:
                on_progress(ProgressEvent(stage=stage, current=current, total=total))

        probe_result: ProbeResult | None = None
        if entry_mode == "bootloader_only":
            _emit(Stage.ENTRY, 0, 1)
            _emit(Stage.ENTRY, 1, 1)
            _emit(Stage.CONNECT, 0, 1)
            await self._connect_with_tcp_retry(driver)
            _emit(Stage.CONNECT, 1, 1)
        elif entry_mode == "app_only":
            _emit(Stage.ENTRY, 0, 1)
            probe_result = await self._enter_via_app_probe(
                driver_name=driver.name,
                probe_names=probe_names,
            )
            _emit(Stage.ENTRY, 1, 1)
            _emit(Stage.CONNECT, 0, 1)
            await self._connect_with_tcp_retry(driver)
            _emit(Stage.CONNECT, 1, 1)
        elif entry_mode == "hardware_only":
            total_strategies = len(self._reset_strategies)
            for idx, strategy in enumerate(self._reset_strategies):
                try:
                    _emit(Stage.ENTRY, 0, 1)
                    await strategy.invoke(self.transport)
                    _emit(Stage.ENTRY, 1, 1)
                    _emit(Stage.CONNECT, 0, 1)
                    await self._connect_with_tcp_retry(driver)
                    _emit(Stage.CONNECT, 1, 1)
                    break
                except BootloaderEntryError:
                    if idx + 1 < total_strategies:
                        _LOGGER.debug("Reset strategy %r failed; trying fallback", strategy.name)
                        continue
                    raise
        else:
            total_strategies = len(self._reset_strategies)
            connected = False
            entry_done = False
            hw_err: BootloaderEntryError | None = None
            for idx, strategy in enumerate(self._reset_strategies):
                entry_done = False
                _emit(Stage.ENTRY, 0, 1)
                try:
                    await strategy.invoke(self.transport)
                except BootloaderEntryError as err:
                    hw_err = err
                    if idx + 1 < total_strategies:
                        _LOGGER.debug("Reset strategy %r failed; trying fallback", strategy.name)
                        continue
                    break
                entry_done = True
                _emit(Stage.ENTRY, 1, 1)
                _emit(Stage.CONNECT, 0, 1)
                try:
                    await self._connect_with_tcp_retry(driver)
                except BootloaderEntryError as err:
                    hw_err = err
                    if idx + 1 < total_strategies:
                        _LOGGER.debug("Bootloader connect after %r failed; trying fallback", strategy.name)
                        continue
                    break
                _emit(Stage.CONNECT, 1, 1)
                connected = True
                break

            if not connected:
                _LOGGER.debug("Hardware reset failed in auto mode; falling back to app probe")
                try:
                    probe_result = await self._enter_via_app_probe(
                        driver_name=driver.name,
                        probe_names=probe_names,
                    )
                    if not entry_done:
                        _emit(Stage.ENTRY, 1, 1)
                        _emit(Stage.CONNECT, 0, 1)
                    await self._connect_with_tcp_retry(driver)
                    _emit(Stage.CONNECT, 1, 1)
                except (BootloaderEntryError, TransportError) as probe_err:
                    if hw_err is not None:
                        raise BootloaderEntryError(
                            f"Auto bootloader entry failed: hardware reset failed ({hw_err}); "
                            f"application probe fallback failed ({probe_err})"
                        ) from hw_err
                    raise

        _emit(Stage.IDENTIFY, 0, 1)
        target = await driver.identify(self.transport)
        _emit(Stage.IDENTIFY, 1, 1)

        if resolved_profile is not None:
            if target.profile is None:
                target = replace(target, profile=resolved_profile)
            elif target.profile != resolved_profile:
                raise ImageValidationError(
                    f"Identified target profile {target.profile.name!r} does not match "
                    f"requested profile {resolved_profile.name!r}"
                )

        return target, probe_result

    async def connect_bootloader(
        self,
        *,
        backend: str,
        entry_mode: EntryMode = "auto",
        probe_names: Sequence[str] | None = None,
        profile: SiliconProfile | str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[BootloaderBackend, TargetInfo]:
        """Enter the target bootloader, connect, identify, and optionally enforce *profile*."""
        if entry_mode not in _VALID_ENTRY_MODES:
            raise ValueError(f"Unsupported entry_mode: {entry_mode!r}")

        driver = self._resolve_driver(backend)
        resolved_profile = self._resolve_profile(profile)

        with high_resolution_timer(1):
            target, _ = await self._enter_and_identify(
                driver,
                entry_mode=entry_mode,
                probe_names=probe_names,
                resolved_profile=resolved_profile,
                on_progress=on_progress,
            )

        return driver, target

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
        with high_resolution_timer(1):
            return await self._flash_impl(
                image,
                backend=backend,
                entry_mode=entry_mode,
                probe_names=probe_names,
                profile=profile,
                erase=erase,
                force=force,
                verify=verify,
                reset_after=reset_after,
                on_progress=on_progress,
            )

    async def _flash_impl(
        self,
        image: FirmwareImage,
        *,
        backend: str,
        entry_mode: EntryMode,
        probe_names: Sequence[str] | None,
        profile: SiliconProfile | str | None,
        erase: EraseMode,
        force: bool,
        verify: bool,
        reset_after: bool,
        on_progress: ProgressCallback | None,
    ) -> FlashResult:
        if entry_mode not in _VALID_ENTRY_MODES:
            raise ValueError(f"Unsupported entry_mode: {entry_mode!r}")
        if erase not in _VALID_ERASE_MODES:
            raise ValueError(f"Unsupported erase mode: {erase!r}")

        driver = self._resolve_driver(backend)
        resolved_profile = self._resolve_profile(profile)

        if isinstance(driver, _PreEntryValidator):
            driver.validate_image(image)

        def _emit(stage: Stage, current: int, total: int) -> None:
            _LOGGER.debug("Stage %s: %d/%d", stage.value, current, total)
            if on_progress is not None:
                on_progress(ProgressEvent(stage=stage, current=current, total=total))

        target, probe_result = await self._enter_and_identify(
            driver,
            entry_mode=entry_mode,
            probe_names=probe_names,
            resolved_profile=None,
            on_progress=on_progress,
        )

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
