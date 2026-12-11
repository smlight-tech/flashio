# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Linux ``gpiod`` v2 GPIO pattern bootloader reset strategy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from flashio.errors import BootloaderEntryError
from flashio.transport.base import ByteTransport

__all__ = [
    "GpioStep",
    "GpiodResetStrategy",
]


@dataclass(frozen=True)
class GpioStep:
    """Single pin transition step in a Linux ``gpiod`` bootloader sequence."""

    line: int
    value: bool
    delay_s: float = 0.0


class GpiodResetStrategy:
    """Linux ``gpiod`` v2 GPIO pattern bootloader entry strategy."""

    name: str = "gpiod"

    def __init__(self, chip: str, steps: Sequence[GpioStep]) -> None:
        self.chip = chip
        self.steps = tuple(steps)

    async def invoke(self, transport: ByteTransport) -> None:
        try:
            import gpiod  # noqa: F401
        except ModuleNotFoundError as err:
            raise BootloaderEntryError("gpiod is required for GpiodResetStrategy; install 'flashio[gpio]'") from err
        raise NotImplementedError("GpiodResetStrategy GPIO execution is not yet implemented")
