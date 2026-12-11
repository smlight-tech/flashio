# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async cross-silicon firmware flashing and runtime-probing I/O core."""

from __future__ import annotations

from importlib.metadata import version

from . import backends, errors, events, firmware, probes, profiles, reset, session, transport
from .backends import BackendRegistry, BootloaderBackend, TiSblBackend
from .errors import (
    BootloaderEntryError,
    FlasherError,
    FlashWriteError,
    ImageError,
    ImageValidationError,
    ProbeError,
    TransportError,
    VerificationError,
)
from .events import AppInfo, FlashResult, ProbeResult, ProgressCallback, ProgressEvent, Stage, TargetInfo
from .firmware import FirmwareImage
from .probes import AppProbe, ProbeRegistry
from .profiles import ProfileRegistry
from .reset import CallbackResetStrategy, NoopResetStrategy, ResetStrategy
from .session import EntryMode, FlashSession, RuntimeSession
from .transport import (
    ByteTransport,
    MemoryTransport,
    RxBuffer,
    SerialControl,
    Transport,
    WebSerialTransport,
    WireTapTransport,
)

__version__ = version("flashio")

__all__ = [
    "AppInfo",
    "AppProbe",
    "BackendRegistry",
    "BootloaderBackend",
    "BootloaderEntryError",
    "ByteTransport",
    "CallbackResetStrategy",
    "EntryMode",
    "FirmwareImage",
    "FlashResult",
    "FlashSession",
    "FlashWriteError",
    "FlasherError",
    "ImageError",
    "ImageValidationError",
    "MemoryTransport",
    "NoopResetStrategy",
    "ProbeError",
    "ProbeRegistry",
    "ProbeResult",
    "ProfileRegistry",
    "ProgressCallback",
    "ProgressEvent",
    "ResetStrategy",
    "RuntimeSession",
    "RxBuffer",
    "SerialControl",
    "Stage",
    "TargetInfo",
    "TiSblBackend",
    "Transport",
    "TransportError",
    "VerificationError",
    "WebSerialTransport",
    "WireTapTransport",
    "__version__",
    "backends",
    "errors",
    "events",
    "firmware",
    "probes",
    "profiles",
    "reset",
    "session",
    "transport",
]
