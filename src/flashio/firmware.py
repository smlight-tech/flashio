# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Firmware image container wrapper integrating ``wirespec``, ``sparsehex``, and ``pygbl``."""

from __future__ import annotations

from collections.abc import Buffer
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sparsehex import HexFormatError, SparseHex
from wirespec import FirmwareFormat, detect_format

from flashio.errors import ImageError

__all__ = [
    "FirmwareImage",
]


@dataclass(frozen=True)
class FirmwareImage:
    """Normalized firmware image ready for pre-flight validation and flashing."""

    raw: bytes
    format: FirmwareFormat
    sparse: SparseHex | None = None
    path: Path | None = None

    @property
    def size(self) -> int:
        """Total mapped byte count (for IHEX) or raw payload byte length."""
        if self.sparse is not None:
            return len(self.sparse)
        return len(self.raw)

    def parse_gbl(self) -> Any:
        """Parse a Silicon Labs EBL / GBLv3 / GBLv4 container via ``pygbl``."""
        import pygbl

        try:
            return pygbl.parse_firmware_image(self.raw)
        except pygbl.GBLError as err:
            raise ImageError(f"Invalid GBL firmware image: {err}") from err

    @classmethod
    def from_bytes(
        cls,
        data: Buffer,
        *,
        format: FirmwareFormat | None = None,
        require_eof: bool = True,
        path: Path | None = None,
    ) -> FirmwareImage:
        """Construct a :class:`FirmwareImage` from in-memory bytes."""
        raw = bytes(memoryview(data).cast("B"))
        detected = detect_format(raw) if format is None else format
        sparse: SparseHex | None = None

        if detected == FirmwareFormat.IHEX:
            try:
                sparse = SparseHex.from_bytes(raw, require_eof=require_eof)
            except HexFormatError as err:
                raise ImageError(f"Invalid Intel HEX firmware image: {err}") from err

        return cls(raw=raw, format=detected, sparse=sparse, path=path)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        *,
        format: FirmwareFormat | None = None,
        require_eof: bool = True,
    ) -> FirmwareImage:
        """Load and classify a :class:`FirmwareImage` from disk."""
        file_path = Path(path)
        raw = file_path.read_bytes()
        hinted = format
        if hinted is None and file_path.suffix.lower() == ".hex":
            hinted = FirmwareFormat.IHEX
        return cls.from_bytes(raw, format=hinted, require_eof=require_eof, path=file_path)
