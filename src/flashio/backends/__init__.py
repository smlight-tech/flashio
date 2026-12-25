# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Bootloader backends."""

from __future__ import annotations

from .base import (
    BACKEND_ENTRY_POINT_GROUP,
    BackendRegistry,
    BootloaderBackend,
    EraseMode,
    ReadableBackend,
    WriteProgressCallback,
)
from .esp import EspBackend, StubImage, default_esp_stub
from .gecko import GeckoBackend
from .sbl import DEFAULT_COALESCE_GAP, SblBackend

__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "DEFAULT_COALESCE_GAP",
    "BackendRegistry",
    "BootloaderBackend",
    "EraseMode",
    "EspBackend",
    "GeckoBackend",
    "ReadableBackend",
    "SblBackend",
    "StubImage",
    "WriteProgressCallback",
    "default_esp_stub",
]
