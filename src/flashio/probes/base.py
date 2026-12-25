# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Application probe protocol and plugin registry."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from flashio._registry import _Registry
from flashio.events import AppInfo
from flashio.transport.base import ByteTransport

__all__ = [
    "PROBE_ENTRY_POINT_GROUP",
    "AppProbe",
    "ProbeRegistry",
]

PROBE_ENTRY_POINT_GROUP = "flashio.probes"


@runtime_checkable
class AppProbe(Protocol):
    """Async protocol for identifying running radio firmware and entering its bootloader."""

    @property
    def name(self) -> str: ...

    @property
    def default_baudrates(self) -> tuple[int, ...]: ...

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        """Probe ``transport`` and return :class:`~flashio.events.AppInfo` if matched, else ``None``."""

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        """Command the running application into bootloader mode.

        Returns:
            The expected bootloader baudrate if it differs from the app baudrate.
        """


class ProbeRegistry(_Registry[AppProbe]):
    """Registry for built-in and externally contributed :class:`AppProbe` implementations."""

    _kind = "Probe"
    _default_group = PROBE_ENTRY_POINT_GROUP
    _protocol = AppProbe

    @classmethod
    def with_defaults(cls, *, load_plugins: bool = True) -> ProbeRegistry:
        """Return a registry populated with built-in probes and optional entry-point plugins."""
        from .ezsp import EzspProbe
        from .gecko import GeckoBootloaderProbe
        from .spinel import SpinelProbe
        from .zerostack import ZeroStackProbe
        from .znp import ZnpProbe

        reg = cls()
        for probe in (ZeroStackProbe(), EzspProbe(), ZnpProbe(), SpinelProbe(), GeckoBootloaderProbe()):
            reg.register(probe)
        if load_plugins:
            reg.load_entry_points(replace=True)
        return reg
