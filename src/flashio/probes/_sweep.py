# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Shared baudrate-sweep application probing helper for FlashSession and RuntimeSession."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Sequence
from dataclasses import replace

from flashio._validation import require_positive_float
from flashio.errors import TransportError
from flashio.events import AppInfo
from flashio.probes.base import AppProbe, ProbeRegistry
from flashio.transport.base import ByteTransport, SerialControl

__all__ = ["probe_with_sweep"]

_LOGGER = logging.getLogger("flashio.probes")


async def probe_with_sweep(
    transport: ByteTransport,
    probes: ProbeRegistry,
    *,
    probe_names: Sequence[str] | None = None,
    timeout: float | None = None,
) -> tuple[AppProbe, AppInfo] | None:
    """Probe ``transport`` across candidates, trying current baudrate first and restoring on miss."""
    if timeout is not None:
        timeout = require_positive_float(timeout, "timeout")
    candidates = [probes.get(name) for name in probe_names] if probe_names is not None else list(probes)
    serial_transport = transport if isinstance(transport, SerialControl) else None
    initial_baud = serial_transport.baudrate if serial_transport is not None else None
    baud_changed = False

    async def _run() -> tuple[AppProbe, AppInfo] | None:
        nonlocal baud_changed
        for probe in candidates:
            if serial_transport is not None and probe.default_baudrates:
                order: list[int] = []
                if initial_baud is not None:
                    order.append(initial_baud)
                for baud in probe.default_baudrates:
                    if baud not in order:
                        order.append(baud)
                for baud in order:
                    if serial_transport.baudrate != baud:
                        _LOGGER.debug("Switching baudrate to %d for probe %s", baud, probe.name)
                        await serial_transport.set_baudrate(baud)
                        baud_changed = True
                    await transport.clear_rx()
                    try:
                        app = await probe.probe(transport)
                    except TimeoutError:
                        _LOGGER.debug("Probe %s timed out at %d baud", probe.name, baud)
                        app = None
                    if app is not None:
                        if app.baudrate is None:
                            app = replace(app, baudrate=baud)
                        _LOGGER.debug("Probe %s matched at %d baud (%s)", probe.name, baud, app.protocol)
                        return probe, app
            else:
                await transport.clear_rx()
                try:
                    app = await probe.probe(transport)
                except TimeoutError:
                    _LOGGER.debug("Probe %s timed out", probe.name)
                    app = None
                if app is not None:
                    if app.baudrate is None and serial_transport is not None:
                        app = replace(app, baudrate=serial_transport.baudrate)
                    _LOGGER.debug("Probe %s matched (%s)", probe.name, app.protocol)
                    return probe, app
        return None

    matched: tuple[AppProbe, AppInfo] | None = None
    try:
        if timeout is not None:
            try:
                async with asyncio.timeout(timeout):
                    matched = await _run()
            except TimeoutError:
                matched = None
        else:
            matched = await _run()
    finally:
        if (
            matched is None
            and baud_changed
            and initial_baud is not None
            and serial_transport is not None
            and serial_transport.baudrate != initial_baud
        ):
            _LOGGER.debug("Restoring initial baudrate %d after probe miss", initial_baud)
            with contextlib.suppress(TransportError, OSError):
                await serial_transport.set_baudrate(initial_baud)

    return matched
