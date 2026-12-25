# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Bootloader backend protocol and plugin registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

from flashio._registry import _Registry
from flashio.events import TargetInfo
from flashio.transport.base import ByteTransport

if TYPE_CHECKING:
    from flashio.firmware import FirmwareImage

__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BackendRegistry",
    "BootloaderBackend",
    "EraseMode",
    "ReadableBackend",
    "WriteProgressCallback",
]

BACKEND_ENTRY_POINT_GROUP = "flashio.backends"

EraseMode = Literal["full", "image"]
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

    async def erase(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        mode: EraseMode = "full",
    ) -> None:
        """Erase the flash regions required for ``image``.

        ``mode="full"`` performs a full-bank erase where supported (e.g., TI SBL), while
        ``mode="image"`` restricts erasure to sectors touched by ``image`` (preserving NVM/NVS).
        Backends whose write protocol erases sectors on-the-fly (Gecko XMODEM, ESP ``FLASH_BEGIN``)
        treat both modes as a no-op; full-chip ESP erase requires calling
        :meth:`~flashio.backends.esp.EspBackend.erase_flash` explicitly.
        """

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


@runtime_checkable
class ReadableBackend(BootloaderBackend, Protocol):
    """Bootloader backend protocol extension for reading target memory regions."""

    async def read_memory(
        self,
        transport: ByteTransport,
        address: int,
        size: int,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> bytes:
        """Read ``size`` bytes starting at ``address`` from target flash/memory."""


class BackendRegistry(_Registry[BootloaderBackend]):
    """Registry for built-in and externally contributed :class:`BootloaderBackend` drivers."""

    _kind = "Backend"
    _default_group = BACKEND_ENTRY_POINT_GROUP
    _protocol = BootloaderBackend

    @classmethod
    def with_defaults(cls, *, load_plugins: bool = True) -> BackendRegistry:
        """Return a registry populated with built-in backends and optional entry-point plugins."""
        from .esp import EspBackend
        from .gecko import GeckoBackend
        from .sbl import SblBackend

        reg = cls()
        for backend in (SblBackend(), GeckoBackend(), EspBackend()):
            reg.register(backend)
        if load_plugins:
            reg.load_entry_points(replace=True)
        return reg
