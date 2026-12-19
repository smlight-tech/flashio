# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for FirmwareImage container loading, segment coalescing, and address reads."""

from __future__ import annotations

import binascii
from pathlib import Path

import pytest
from sparsehex import SparseHex
from wirespec import FirmwareFormat

from flashio import FirmwareImage, ImageError, ImageSegment


def test_firmware_image_ihex_segments_coalescing_and_reads(tmp_path: Path) -> None:
    sh = SparseHex()
    sh.put_bytes(0x0000, b"\x11\x22\x33\x44")
    sh.put_bytes(0x0008, b"\x55\x66\x77\x88")
    sh.put_bytes(0x2000, b"\xaa\xbb\xcc\xdd")
    hex_bytes = sh.to_bytes()

    hex_path = tmp_path / "app.hex"
    hex_path.write_bytes(hex_bytes)

    image = FirmwareImage.from_file(hex_path)
    assert image.format == FirmwareFormat.IHEX
    assert image.path == hex_path
    assert image.size == 12

    raw_segments = image.segments()
    assert len(raw_segments) == 3
    assert raw_segments[0] == ImageSegment(0x0000, b"\x11\x22\x33\x44")
    assert raw_segments[0].end == 0x0004
    assert raw_segments[0].crc32 == (binascii.crc32(b"\x11\x22\x33\x44") & 0xFFFFFFFF)

    coalesced = image.segments(max_gap=2047, fill=0xFF)
    assert len(coalesced) == 2
    assert coalesced[0] == ImageSegment(0x0000, b"\x11\x22\x33\x44\xff\xff\xff\xff\x55\x66\x77\x88")
    assert coalesced[1] == ImageSegment(0x2000, b"\xaa\xbb\xcc\xdd")

    assert image.read_word(0x0000) == b"\x11\x22\x33\x44"
    assert image.read_word(0x0004) is None
    assert image.read_bytes(0x2000, 2) == b"\xaa\xbb"
    assert image.read_bytes(0x2000, 0) == b""


def test_firmware_image_ihex_requires_eof_by_default() -> None:
    truncated_ihex = b":040000001122334452\r\n"
    with pytest.raises(ImageError, match="Invalid Intel HEX"):
        FirmwareImage.from_bytes(truncated_ihex)

    permissive = FirmwareImage.from_bytes(truncated_ihex, require_eof=False)
    assert permissive.size == 4
    assert permissive.read_word(0x0000) == b"\x11\x22\x33\x44"


def test_firmware_image_raw_binary_with_base_address_and_validation() -> None:
    payload = b"\xde\xad\xbe\xef\x01\x02\x03\x04"
    image = FirmwareImage.from_bytes(payload, format=FirmwareFormat.RAW_BIN, base_address=0x1000)
    assert image.format == FirmwareFormat.RAW_BIN
    assert image.size == 8
    assert image.segments() == (ImageSegment(0x1000, payload),)
    assert image.read_word(0x1000) == b"\xde\xad\xbe\xef"
    assert image.read_word(0x1004) == b"\x01\x02\x03\x04"
    assert image.read_word(0x0FFC) is None
    assert image.read_word(0x1006) is None

    empty = FirmwareImage.from_bytes(b"", format=FirmwareFormat.RAW_BIN)
    assert empty.segments() == ()

    with pytest.raises(ImageError, match="base_address"):
        FirmwareImage.from_bytes(payload, base_address=-1)
    with pytest.raises(ImageError, match="base_address"):
        FirmwareImage.from_bytes(payload, base_address=True)
    with pytest.raises(ImageError, match="max_gap"):
        image.segments(max_gap=-1)
    with pytest.raises(ImageError, match="fill"):
        image.segments(fill=256)
    with pytest.raises(ImageError, match="align"):
        image.segments(align=0)
    with pytest.raises(ImageError, match="align"):
        image.segments(align=-4)
    with pytest.raises(ImageError, match="align"):
        image.segments(align=True)


def test_firmware_image_segments_word_alignment_padding_and_same_word_merge() -> None:
    sh = SparseHex()
    # Unaligned start and end within a single word: [0x0001..0x0003) -> [0x0000..0x0004)
    sh.put_bytes(0x0001, b"\xaa\xbb")
    # Two separate non-overlapping segments sharing the same 4-byte word: [0x0010..0x0012) and [0x0013..0x0014)
    sh.put_bytes(0x0010, b"\x11\x22")
    sh.put_bytes(0x0013, b"\x33")
    # Trailing unaligned segment: [0x0020..0x0025) -> [0x0020..0x0028)
    sh.put_bytes(0x0020, b"\x01\x02\x03\x04\x05")

    image = FirmwareImage.from_bytes(sh.to_bytes())
    aligned = image.segments(align=4, fill=0xFF)
    assert aligned == (
        ImageSegment(0x0000, b"\xff\xaa\xbb\xff"),
        ImageSegment(0x0010, b"\x11\x22\xff\x33"),
        ImageSegment(0x0020, b"\x01\x02\x03\x04\x05\xff\xff\xff"),
    )

    # Raw binary with unaligned length also pads cleanly to 4-byte boundary.
    raw_img = FirmwareImage.from_bytes(b"\xde\xad\xbe", format=FirmwareFormat.RAW_BIN, base_address=0x1001)
    assert raw_img.segments(align=4, fill=0xFF) == (ImageSegment(0x1000, b"\xff\xde\xad\xbe"),)


def test_firmware_image_from_segments_and_aligned() -> None:
    seg1 = ImageSegment(0x0001, b"\xaa\xbb")
    seg2 = ImageSegment(0x0010, b"\x11\x22\x33\x44")
    img = FirmwareImage.from_segments([seg1, seg2])

    assert img.format == FirmwareFormat.IHEX
    assert img.size == 6
    assert img.segments() == (seg1, seg2)
    assert img.read_bytes(0x0001, 2) == b"\xaa\xbb"
    assert img.read_bytes(0x0010, 4) == b"\x11\x22\x33\x44"

    aligned_img = img.aligned(4)
    assert aligned_img is not img
    assert aligned_img.segments() == (
        ImageSegment(0x0000, b"\xff\xaa\xbb\xff"),
        ImageSegment(0x0010, b"\x11\x22\x33\x44"),
    )
    assert aligned_img.aligned(4) is aligned_img

    with pytest.raises(ImageError, match="Cannot construct a elf FirmwareImage"):
        FirmwareImage.from_segments([seg2], format=FirmwareFormat.ELF)
    with pytest.raises(ImageError, match="Cannot construct a gbl3 FirmwareImage"):
        FirmwareImage.from_segments([seg2], format=FirmwareFormat.GBL3)
    with pytest.raises(ImageError, match="Overlapping firmware segments"):
        FirmwareImage.from_segments([ImageSegment(0x1000, b"\xaa\xbb\xcc\xdd"), ImageSegment(0x1002, b"\x11\x22")])
    with pytest.raises(ImageError, match="alignment"):
        img.aligned(0)

    # Single-segment RAW_BIN preserves raw bytes and base_address across aligned().
    raw_img = FirmwareImage.from_bytes(b"\xde\xad\xbe", format=FirmwareFormat.RAW_BIN, base_address=0x1001)
    aligned_raw = raw_img.aligned(4)
    assert aligned_raw.format == FirmwareFormat.RAW_BIN
    assert aligned_raw.base_address == 0x1000
    assert aligned_raw.raw == b"\xff\xde\xad\xbe"

    # ELF images must reject aligned(1) just like aligned(4).
    elf_img = FirmwareImage.from_bytes(b"\x7fELF" + b"\x00" * 60)
    with pytest.raises(ImageError, match="ELF"):
        elf_img.aligned(1)

    assert img.aligned(1) is img
    empty_img = FirmwareImage.from_segments([])
    assert empty_img.aligned(4) is empty_img
    with pytest.raises(ImageError, match="fill byte"):
        img.aligned(4, fill=256)
    with pytest.raises(ImageError, match="max_gap"):
        img.aligned(4, max_gap=-1)
    with pytest.raises(ImageError, match="Expected ImageSegment"):
        FirmwareImage.from_segments(["not-a-segment"])  # type: ignore[list-item]
