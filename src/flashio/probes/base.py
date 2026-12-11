# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Application probe protocol and plugin registry."""

from __future__ import annotations

from collections.abc import Iterator
from importlib.metadata import entry_points
from typing import Protocol, runtime_checkable

from flashio.events import AppInfo
from flashio.transport.base import ByteTransport

__all__ = [
    "PROBE_ENTRY_POINT_GROUP",
    "AppProbe",
    "EzspProbe",
    "ProbeRegistry",
    "SpinelProbe",
    "ZeroStackProbe",
    "ZnpProbe",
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

        Returns the expected bootloader baudrate if it differs from the app baudrate.
        """


class ProbeRegistry:
    """Registry for built-in and externally contributed :class:`AppProbe` implementations."""

    def __init__(self) -> None:
        self._probes: dict[str, AppProbe] = {}

    def register(self, probe: AppProbe, *, name: str | None = None, replace: bool = False) -> None:
        key = probe.name if name is None else name
        if not key:
            raise ValueError("Probe name must be non-empty")
        if not replace and key in self._probes:
            raise ValueError(f"Probe {key!r} is already registered")
        self._probes[key] = probe

    def get(self, name: str) -> AppProbe:
        try:
            return self._probes[name]
        except KeyError as err:
            raise KeyError(f"Unknown probe {name!r}") from err

    def names(self) -> tuple[str, ...]:
        return tuple(self._probes)

    def __contains__(self, name: str) -> bool:
        return name in self._probes

    def __iter__(self) -> Iterator[AppProbe]:
        return iter(self._probes.values())

    def load_entry_points(self, *, group: str = PROBE_ENTRY_POINT_GROUP, replace: bool = False) -> int:
        """Discover and register probes advertised via ``importlib.metadata`` entry points."""
        loaded = 0
        for ep in entry_points(group=group):
            obj = ep.load()
            probe: AppProbe = obj() if isinstance(obj, type) else obj
            self.register(probe, name=ep.name, replace=replace)
            loaded += 1
        return loaded

    @classmethod
    def with_defaults(cls, *, load_plugins: bool = True) -> ProbeRegistry:
        """Return a registry populated with built-in probes and optional entry-point plugins."""
        reg = cls()
        for probe in (EzspProbe(), ZnpProbe(), SpinelProbe(), ZeroStackProbe()):
            reg.register(probe)
        if load_plugins:
            reg.load_entry_points(replace=True)
        return reg


class _StubProbe:
    name: str
    default_baudrates: tuple[int, ...] = (115200,)

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        raise NotImplementedError(f"{type(self).__name__}.probe() is not yet implemented")

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        raise NotImplementedError(f"{type(self).__name__}.enter_bootloader() is not yet implemented")


class EzspProbe(_StubProbe):
    """Silicon Labs ASHv2 / EZSP application probe placeholder."""

    name = "ezsp"
    default_baudrates = (115200, 460800)


class ZnpProbe(_StubProbe):
    """TI Z-Stack MT / ZNP application probe placeholder."""

    name = "znp"
    default_baudrates = (115200, 460800, 500000)


class SpinelProbe(_StubProbe):
    """OpenThread HDLC-Lite / Spinel application probe placeholder."""

    name = "spinel"
    default_baudrates = (460800, 115200)


class ZeroStackProbe(_StubProbe):
    """ZeroStack runtime protocol probe & mode-switcher placeholder."""

    name = "zerostack"
    default_baudrates = (460800, 115200, 921600)
