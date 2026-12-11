# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Serial DTR/RTS and flip-flop (BSL2) bootloader reset strategies."""

from __future__ import annotations

from flashio.errors import BootloaderEntryError
from flashio.transport.base import ByteTransport, SerialControl

__all__ = [
    "Bsl2ResetStrategy",
    "DtrRtsResetStrategy",
]


class DtrRtsResetStrategy:
    """Standard DTR/RTS serial pin toggle bootloader entry strategy."""

    name: str = "dtr_rts"

    def __init__(self, *, dtr_active_high: bool = False, inverted: bool = False) -> None:
        self.dtr_active_high = dtr_active_high
        self.inverted = inverted

    async def invoke(self, transport: ByteTransport) -> None:
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("DtrRtsResetStrategy requires a SerialControl-capable transport")
        raise NotImplementedError("DtrRtsResetStrategy pulse sequence is not yet implemented")


class Bsl2ResetStrategy:
    """Flip-flop (BSL2) DTR/RTS bootloader entry strategy."""

    name: str = "bsl2"

    def __init__(self, *, inverted: bool = False) -> None:
        self.inverted = inverted

    async def invoke(self, transport: ByteTransport) -> None:
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("Bsl2ResetStrategy requires a SerialControl-capable transport")
        raise NotImplementedError("Bsl2ResetStrategy flip-flop sequence is not yet implemented")
