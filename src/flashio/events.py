# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Structured event, probe, target, and session result dataclasses."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType

from wirespec import SiliconProfile

__all__ = [
    "AppInfo",
    "FlashResult",
    "ProbeResult",
    "ProgressCallback",
    "ProgressEvent",
    "Stage",
    "TargetInfo",
]


class Stage(StrEnum):
    """Lifecycle stages emitted during a flashing session."""

    ENTRY = "entry"
    CONNECT = "connect"
    IDENTIFY = "identify"
    VALIDATE = "validate"
    ERASE = "erase"
    WRITE = "write"
    VERIFY = "verify"
    RESET = "reset"


@dataclass(frozen=True)
class ProgressEvent:
    """Structured progress update emitted by :class:`~flashio.session.FlashSession`."""

    stage: Stage
    current: int
    total: int


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass(frozen=True)
class AppInfo:
    """Metadata describing a running radio application."""

    protocol: str
    baudrate: int | None = None
    version: str | None = None
    target_hint: str | None = None
    bootloader_backend: str | None = None
    metadata: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, MappingProxyType):
            object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class ProbeResult:
    """Result returned by an :class:`~flashio.probes.base.AppProbe`."""

    app: AppInfo
    entered_bootloader: bool = False
    bootloader_baudrate: int | None = None


@dataclass(frozen=True)
class TargetInfo:
    """Immutable target identification returned by a bootloader backend."""

    backend: str
    chip_name: str
    flash_size: int
    profile: SiliconProfile | None = None
    primary_ieee: int | None = None
    secondary_ieee: int | None = None
    bootloader_version: str | None = None
    metadata: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, MappingProxyType):
            object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))


@dataclass(frozen=True)
class FlashResult:
    """Outcome summary returned by :meth:`~flashio.session.FlashSession.flash`."""

    target: TargetInfo
    bytes_written: int
    verified: bool
    probe: ProbeResult | None = None
