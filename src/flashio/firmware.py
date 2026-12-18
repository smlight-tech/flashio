# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Firmware image container wrapper integrating ``wirespec``, ``sparsehex``, and ``pygbl``."""

from __future__ import annotations

import binascii
import itertools
import os
from collections.abc import Buffer, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from sparsehex import HexFormatError, SparseHex
from wirespec import FirmwareFormat, detect_format

from flashio.errors import ImageError

if TYPE_CHECKING:
    import pygbl

__all__ = [
    "FirmwareImage",
    "ImageSegment",
]


@dataclass(frozen=True)
class ImageSegment:
    """Contiguous target-addressable firmware byte segment."""

    address: int
    data: bytes

    def __post_init__(self) -> None:
        if isinstance(self.address, bool) or self.address < 0:
            raise ValueError(f"Segment address must be a non-negative integer, got {self.address!r}")

    @property
    def size(self) -> int:
        """Byte length of this segment."""
        return len(self.data)

    @property
    def end(self) -> int:
        """Exclusive end address of this segment."""
        return self.address + len(self.data)

    @property
    def crc32(self) -> int:
        """Standard IEEE 802.3 CRC32 over this segment's bytes."""
        return binascii.crc32(self.data) & 0xFFFFFFFF


@dataclass(frozen=True)
class FirmwareImage:
    """Normalized firmware image ready for pre-flight validation and flashing."""

    raw: bytes
    format: FirmwareFormat
    sparse: SparseHex | None = None
    base_address: int = 0
    path: Path | None = None

    def __post_init__(self) -> None:
        if isinstance(self.base_address, bool) or self.base_address < 0:
            raise ImageError(f"base_address must be a non-negative integer, got {self.base_address!r}")

    @property
    def size(self) -> int:
        """Total mapped byte count (for IHEX) or raw payload byte length."""
        if self.sparse is not None:
            return len(self.sparse)
        return len(self.raw)

    def segments(self, *, max_gap: int = 0, fill: int = 0xFF, align: int = 1) -> tuple[ImageSegment, ...]:
        """Return contiguous target-addressable segments, optionally coalescing gaps and aligning boundaries."""
        if isinstance(max_gap, bool) or max_gap < 0:
            raise ImageError(f"max_gap must be a non-negative integer, got {max_gap!r}")
        if isinstance(fill, bool) or not 0 <= fill <= 0xFF:
            raise ImageError(f"fill byte must be in 0..255, got {fill!r}")
        if isinstance(align, bool) or align < 1:
            raise ImageError(f"align must be a positive integer, got {align!r}")
        if self.format == FirmwareFormat.ELF:
            raise ImageError(
                "Cannot extract raw flash segments from an ELF container; convert to Intel HEX or raw binary first"
            )

        raw_segments: tuple[ImageSegment, ...]
        if self.sparse is not None:
            source = self.sparse.coalesce(max_gap=max_gap, fill=fill) if max_gap > 0 else self.sparse
            raw_segments = tuple(ImageSegment(seg.address, bytes(seg.data)) for seg in source)
        elif not self.raw:
            return ()
        else:
            raw_segments = (ImageSegment(self.base_address, self.raw),)

        if align == 1 or not raw_segments:
            return raw_segments

        fill_byte = bytes((fill,))
        aligned: list[ImageSegment] = []
        prev_orig_end: int | None = None

        for seg in raw_segments:
            if prev_orig_end is not None and seg.address < prev_orig_end:
                raise ImageError(
                    f"Overlapping firmware segments: 0x{seg.address:08X} starts before "
                    f"previous end 0x{prev_orig_end:08X}"
                )

            aligned_start = (seg.address // align) * align
            aligned_end = ((seg.end + align - 1) // align) * align

            if aligned and aligned_start < aligned[-1].end:
                prev = aligned[-1]
                assert prev_orig_end is not None
                # Trim trailing alignment padding of previous segment back to its original end,
                # fill the inter-segment gap, append this segment, and re-pad to aligned_end.
                prev_raw_len = prev_orig_end - prev.address
                gap = seg.address - prev_orig_end
                merged_data = (
                    prev.data[:prev_raw_len] + fill_byte * gap + seg.data + fill_byte * (aligned_end - seg.end)
                )
                aligned[-1] = ImageSegment(prev.address, merged_data)
            else:
                lead_pad = fill_byte * (seg.address - aligned_start)
                trail_pad = fill_byte * (aligned_end - seg.end)
                aligned.append(ImageSegment(aligned_start, lead_pad + seg.data + trail_pad))

            prev_orig_end = seg.end

        return tuple(aligned)

    def read_bytes(self, address: int, length: int) -> bytes | None:
        """Read ``length`` bytes starting at target ``address``, or ``None`` if unmapped."""
        if isinstance(address, bool) or address < 0:
            raise ImageError(f"address must be a non-negative integer, got {address!r}")
        if isinstance(length, bool) or length < 0:
            raise ImageError(f"length must be a non-negative integer, got {length!r}")
        if length == 0:
            return b""

        if self.sparse is not None:
            chunk = self.sparse.get_bytes(address, length)
            return bytes(chunk) if chunk is not None else None

        rel = address - self.base_address
        if rel < 0 or rel + length > len(self.raw):
            return None
        return self.raw[rel : rel + length]

    def read_word(self, address: int) -> bytes | None:
        """Read a 4-byte word at target ``address``, or ``None`` if unmapped."""
        return self.read_bytes(address, 4)

    def aligned(self, alignment: int = 4, *, fill: int = 0xFF, max_gap: int = 0) -> FirmwareImage:
        """Return a :class:`FirmwareImage` with all segments aligned to ``alignment`` bytes."""
        if isinstance(alignment, bool) or alignment < 1:
            raise ImageError(f"alignment must be a positive integer, got {alignment!r}")
        if isinstance(fill, bool) or not 0 <= fill <= 0xFF:
            raise ImageError(f"fill byte must be in 0..255, got {fill!r}")
        if isinstance(max_gap, bool) or max_gap < 0:
            raise ImageError(f"max_gap must be a non-negative integer, got {max_gap!r}")
        if self.format == FirmwareFormat.ELF:
            raise ImageError("ELF images require external objcopy/conversion before alignment")
        if alignment == 1 and max_gap == 0:
            return self
        raw_segments = self.segments(max_gap=max_gap, fill=fill)
        if not raw_segments:
            return self
        if max_gap == 0 and all(seg.address % alignment == 0 and seg.size % alignment == 0 for seg in raw_segments):
            return self
        aligned_segments = self.segments(max_gap=max_gap, fill=fill, align=alignment)
        return FirmwareImage.from_segments(aligned_segments, format=self.format)

    @classmethod
    def from_segments(
        cls,
        segments: Sequence[ImageSegment],
        *,
        format: FirmwareFormat = FirmwareFormat.IHEX,
    ) -> FirmwareImage:
        """Construct a :class:`FirmwareImage` from explicit target-addressable segments."""
        if format not in (FirmwareFormat.IHEX, FirmwareFormat.RAW_BIN):
            raise ImageError(f"Cannot construct a {format.value} FirmwareImage from raw segments")
        non_empty: list[ImageSegment] = []
        for seg in segments:
            if not isinstance(seg, ImageSegment):
                raise ImageError(f"Expected ImageSegment, got {type(seg).__name__}")
            if seg.data:
                non_empty.append(seg)
        non_empty.sort(key=lambda s: s.address)
        for prev, curr in itertools.pairwise(non_empty):
            if curr.address < prev.end:
                raise ImageError(
                    f"Overlapping firmware segments at 0x{curr.address:08X} (previous ended at 0x{prev.end:08X})"
                )
        sh = SparseHex()
        for seg in non_empty:
            sh.put_bytes(seg.address, seg.data)
        if format == FirmwareFormat.RAW_BIN and len(non_empty) == 1:
            return cls(
                raw=non_empty[0].data,
                format=format,
                base_address=non_empty[0].address,
                sparse=sh,
            )
        return cls(raw=b"", format=format, sparse=sh)

    def parse_gbl(self) -> pygbl.FirmwareImage:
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
        base_address: int = 0,
        path: Path | None = None,
    ) -> FirmwareImage:
        """Construct a :class:`FirmwareImage` from in-memory bytes."""
        if isinstance(base_address, bool) or base_address < 0:
            raise ImageError(f"base_address must be a non-negative integer, got {base_address!r}")

        raw = bytes(memoryview(data).cast("B"))
        detected = detect_format(raw) if format is None else format
        sparse: SparseHex | None = None

        if detected == FirmwareFormat.IHEX:
            try:
                sparse = SparseHex.from_bytes(raw, require_eof=require_eof)
            except HexFormatError as err:
                raise ImageError(f"Invalid Intel HEX firmware image: {err}") from err

        return cls(
            raw=raw,
            format=detected,
            sparse=sparse,
            base_address=base_address,
            path=path,
        )

    @classmethod
    def from_file(
        cls,
        path: str | os.PathLike[str],
        *,
        format: FirmwareFormat | None = None,
        require_eof: bool = True,
        base_address: int = 0,
    ) -> FirmwareImage:
        """Load and classify a :class:`FirmwareImage` from disk."""
        file_path = Path(path)
        raw = file_path.read_bytes()
        hinted = format
        if hinted is None and file_path.suffix.lower() == ".hex":
            hinted = FirmwareFormat.IHEX
        return cls.from_bytes(
            raw,
            format=hinted,
            require_eof=require_eof,
            base_address=base_address,
            path=file_path,
        )
