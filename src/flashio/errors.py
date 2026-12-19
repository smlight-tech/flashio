# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Typed exception hierarchy for flashio."""

from __future__ import annotations

__all__ = [
    "BootloaderEntryError",
    "FlashWriteError",
    "FlasherError",
    "ImageError",
    "ImageValidationError",
    "ProbeError",
    "TransportError",
    "UnsupportedTargetError",
    "VerificationError",
]


class FlasherError(Exception):
    """Base exception for all flashio errors."""


class TransportError(FlasherError):
    """Transport open, read, write, line-control, or EOF failure."""


class BootloaderEntryError(FlasherError):
    """Failure invoking or synchronizing with a target bootloader."""


class ProbeError(FlasherError):
    """Failure probing or switching a running target application."""


class ImageError(FlasherError):
    """Malformed or unsupported firmware image container."""


class ImageValidationError(FlasherError):
    """Firmware image violates target silicon safety or memory-map constraints."""


class FlashWriteError(FlasherError):
    """Target rejected an erase or flash write operation."""


class VerificationError(FlasherError):
    """Post-write verification mismatch (CRC32, read-back, or slot confirmation)."""


class UnsupportedTargetError(FlasherError):
    """Target silicon or hardware revision is not supported by this backend."""
