# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Bootloader backend protocol and plugin registry."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from importlib.metadata import entry_points
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from flashio.events import TargetInfo
from flashio.transport.base import ByteTransport

if TYPE_CHECKING:
    from flashio.firmware import FirmwareImage

__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendRegistry",
    "BootloaderBackend",
    "GeckoBackend",
    "McumgrBackend",
    "WriteProgressCallback",
]

BACKEND_ENTRY_POINT_GROUP = "flashio.backends"

WriteProgressCallback = Callable[[int, int], None]


@runtime_checkable
class BootloaderBackend(Protocol):
    """Async bootloader driver protocol for validating, erasing, writing, verifying, and resetting."""

    @property
    def name(self) -> str: ...

    async def connect(self, transport: ByteTransport) -> None:
        """Synchronize with the target bootloader."""

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        """Query and return immutable target identification."""

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        """Pre-flight validate ``image`` against ``target`` before any erase."""

    async def erase(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        """Erase the flash regions required for ``image``."""

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        """Program ``image`` into target flash."""

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        """Verify programmed flash contents against ``image``."""

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        """Reset the target out of bootloader mode into the programmed application."""


class BackendRegistry:
    """Registry for built-in and externally contributed :class:`BootloaderBackend` drivers."""

    def __init__(self) -> None:
        self._backends: dict[str, BootloaderBackend] = {}

    def register(
        self,
        backend: BootloaderBackend,
        *,
        name: str | None = None,
        replace: bool = False,
    ) -> None:
        key = backend.name if name is None else name
        if not key:
            raise ValueError("Backend name must be non-empty")
        if not replace and key in self._backends:
            raise ValueError(f"Backend {key!r} is already registered")
        self._backends[key] = backend

    def get(self, name: str) -> BootloaderBackend:
        try:
            return self._backends[name]
        except KeyError as err:
            raise KeyError(f"Unknown backend {name!r}") from err

    def names(self) -> tuple[str, ...]:
        return tuple(self._backends)

    def __contains__(self, name: str) -> bool:
        return name in self._backends

    def __iter__(self) -> Iterator[BootloaderBackend]:
        return iter(self._backends.values())

    def load_entry_points(
        self,
        *,
        group: str = BACKEND_ENTRY_POINT_GROUP,
        replace: bool = False,
    ) -> int:
        """Discover and register backends advertised via ``importlib.metadata`` entry points."""
        loaded = 0
        for ep in entry_points(group=group):
            obj = ep.load()
            backend: BootloaderBackend = obj() if isinstance(obj, type) else obj
            self.register(backend, name=ep.name, replace=replace)
            loaded += 1
        return loaded

    @classmethod
    def with_defaults(cls, *, load_plugins: bool = True) -> BackendRegistry:
        """Return a registry populated with built-in backends and optional entry-point plugins."""
        from .ti_sbl import TiSblBackend

        reg = cls()
        for backend in (TiSblBackend(), GeckoBackend(), McumgrBackend()):
            reg.register(backend)
        if load_plugins:
            reg.load_entry_points(replace=True)
        return reg


class _StubBackend:
    name: str

    async def connect(self, transport: ByteTransport) -> None:
        raise NotImplementedError(f"{type(self).__name__}.connect() is not yet implemented")

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        raise NotImplementedError(f"{type(self).__name__}.identify() is not yet implemented")

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        raise NotImplementedError(f"{type(self).__name__}.validate() is not yet implemented")

    async def erase(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        raise NotImplementedError(f"{type(self).__name__}.erase() is not yet implemented")

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        raise NotImplementedError(f"{type(self).__name__}.write() is not yet implemented")

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        raise NotImplementedError(f"{type(self).__name__}.verify() is not yet implemented")

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        raise NotImplementedError(f"{type(self).__name__}.reset() is not yet implemented")


class GeckoBackend(_StubBackend):
    """Silicon Labs Gecko Bootloader (XMODEM-CRC / GBL) backend placeholder."""

    name = "gecko"


class McumgrBackend(_StubBackend):
    """Zephyr / MCUboot SMP (mcumgr) backend placeholder."""

    name = "mcumgr"
