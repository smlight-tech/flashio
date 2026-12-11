# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""TI SimpleLink F2 / P10 ROM Serial Bootloader backend.

Probe order invariant (SWRA466 / SWCU185 / SWCU194):
1. Synchronize via ``SBL_SYNC`` (``0x55 0x55``).
2. Read ARM ``CPU_SCB:CPUID`` at ``0xE000ED00`` (``wirespec.sbl_f2.CPU_SCB_CPUID_ADDR``)
   and decode it via ``wirespec.sbl_f2.decode_cpuid()`` **before** issuing any
   ``FCFG1`` or ``FLASH`` register read so Cortex-M3/M4F (CC2652P / CC2652P7 / CC1352P7)
   and Cortex-M33 (CC2674P10 / CC1354P10) memory maps are distinguished cleanly without
   triggering bus-fault NACK probes.
3. Read ``FCFG1:ICEPICK_DEVICE_ID``, ``FCFG1:USER_ID``, and ``FLASH:FLASH_SIZE`` from
   the selected F2/P10 peripheral base.
"""

from __future__ import annotations

from collections.abc import Buffer

from wirespec.sbl_f2 import CPU_SCB_CPUID_ADDR, CpuId, decode_cpuid

from flashio.backends.base import WriteProgressCallback
from flashio.events import TargetInfo
from flashio.firmware import FirmwareImage
from flashio.transport.base import ByteTransport

__all__ = [
    "CPU_SCB_CPUID_ADDR",
    "TiSblBackend",
]


class TiSblBackend:
    """TI SimpleLink F2 / P10 ROM Serial Bootloader backend scaffold."""

    name: str = "ti_sbl"
    cpuid_addr: int = CPU_SCB_CPUID_ADDR

    @staticmethod
    def decode_target_cpuid(raw: Buffer | int) -> CpuId:
        """Decode ``CPU_SCB:CPUID`` (``0xE000ED00``) to select M4F vs M33 F2/P10 register bases."""
        return decode_cpuid(raw)

    async def connect(self, transport: ByteTransport) -> None:
        raise NotImplementedError("TiSblBackend.connect() is not yet implemented")

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        raise NotImplementedError("TiSblBackend.identify() is not yet implemented")

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        raise NotImplementedError("TiSblBackend.validate() is not yet implemented")

    async def erase(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        raise NotImplementedError("TiSblBackend.erase() is not yet implemented")

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: WriteProgressCallback | None = None,
    ) -> None:
        raise NotImplementedError("TiSblBackend.write() is not yet implemented")

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        raise NotImplementedError("TiSblBackend.verify() is not yet implemented")

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        raise NotImplementedError("TiSblBackend.reset() is not yet implemented")
