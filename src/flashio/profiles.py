# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Pluggable silicon profile registry and built-in board slot profiles (e.g. SMHUB)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from wirespec import SiliconProfile

from flashio._registry import _Registry
from flashio._validation import require_non_negative_int, require_positive_int
from flashio.reset.base import ResetStrategy
from flashio.reset.gpio import (
    GpiodResetStrategy,
    NamedGpiodResetStrategy,
    make_active_low_boot_pattern,
)

__all__ = [
    "PROFILE_ENTRY_POINT_GROUP",
    "SMHUB_CC_PROFILE",
    "SMHUB_EFR_PROFILE",
    "SMHUB_PROFILES",
    "SMHUB_USER_PROFILE",
    "BoardProfile",
    "ProfileRegistry",
]

PROFILE_ENTRY_POINT_GROUP = "flashio.profiles"


@dataclass(frozen=True, slots=True)
class BoardProfile:
    """Host board radio-slot hardware profile (UART path, GPIO reset lines, default backend)."""

    name: str
    port: str
    backend: str | None
    gpio_chip: str
    reset_line: int
    boot_line: int
    reset_line_name: str
    boot_line_name: str
    default_baudrate: int = 115200

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("BoardProfile.name must be non-empty")
        if not self.port:
            raise ValueError("BoardProfile.port must be non-empty")
        if not self.gpio_chip:
            raise ValueError("BoardProfile.gpio_chip must be non-empty")
        require_non_negative_int(self.reset_line, "reset_line")
        require_non_negative_int(self.boot_line, "boot_line")
        if self.reset_line == self.boot_line:
            raise ValueError("reset_line and boot_line must be distinct")
        if not self.reset_line_name or not self.boot_line_name:
            raise ValueError("reset_line_name and boot_line_name must be non-empty")
        require_positive_int(self.default_baudrate, "default_baudrate")

    def reset_strategy(
        self,
        *,
        by_name: bool = True,
        step_delay_s: float = 0.1,
        settle_delay_s: float = 0.1,
        consumer: str = "flashio",
        dev_root: Path = Path("/dev"),
    ) -> ResetStrategy:
        """Build a Linux ``gpiod`` v2 reset strategy for this board slot.

        When *by_name* is ``True`` (default), resolves the DTS line names
        (e.g. ``"cc_rst"`` / ``"cc_flsh"``) at invocation time so the profile
        remains valid across kernel versions where ``gpiochipN`` numbering shifts.
        When *by_name* is ``False``, binds directly to ``gpio_chip`` and line offsets.
        """
        if by_name:
            return NamedGpiodResetStrategy(
                self.reset_line_name,
                self.boot_line_name,
                step_delay_s=step_delay_s,
                consumer=consumer,
                settle_delay_s=settle_delay_s,
                dev_root=dev_root,
            )
        return GpiodResetStrategy(
            self.gpio_chip,
            make_active_low_boot_pattern(self.reset_line, self.boot_line, step_delay_s=step_delay_s),
            consumer=consumer,
            settle_delay_s=settle_delay_s,
        )


# SMHUB radio slot profiles (verified against SMHUB Linux 6.18 `gpioinfo`):
# - CC2652/CC2674 slot:  /dev/ttyS1, gpiochip2 line 11 ("cc_rst") & line 12 ("cc_flsh")
# - EFR32 slot:          /dev/ttyS2, gpiochip3 line 7  ("efr32_rst") & line 6 ("efr32_flsh")
# - User/Addon slot:     /dev/ttyS3, gpiochip3 line 1  ("addon_rst") & line 0 ("addon_flsh")
SMHUB_CC_PROFILE = BoardProfile(
    name="smhub-cc",
    port="/dev/ttyS1",
    backend="sbl",
    gpio_chip="/dev/gpiochip2",
    reset_line=11,
    boot_line=12,
    reset_line_name="cc_rst",
    boot_line_name="cc_flsh",
)

SMHUB_EFR_PROFILE = BoardProfile(
    name="smhub-efr",
    port="/dev/ttyS2",
    backend="gecko",
    gpio_chip="/dev/gpiochip3",
    reset_line=7,
    boot_line=6,
    reset_line_name="efr32_rst",
    boot_line_name="efr32_flsh",
)

SMHUB_USER_PROFILE = BoardProfile(
    name="smhub-user",
    port="/dev/ttyS3",
    backend=None,
    gpio_chip="/dev/gpiochip3",
    reset_line=1,
    boot_line=0,
    reset_line_name="addon_rst",
    boot_line_name="addon_flsh",
)

SMHUB_PROFILES: Mapping[str, BoardProfile] = MappingProxyType(
    {
        "smhub-cc": SMHUB_CC_PROFILE,
        "smhub-efr": SMHUB_EFR_PROFILE,
        "smhub-user": SMHUB_USER_PROFILE,
        "smhub-addon": SMHUB_USER_PROFILE,
    }
)


class ProfileRegistry(_Registry[SiliconProfile]):
    """Registry for built-in and externally contributed :class:`wirespec.SiliconProfile` specs."""

    _kind = "Silicon profile"
    _default_group = PROFILE_ENTRY_POINT_GROUP
    _protocol = SiliconProfile

    @classmethod
    def with_defaults(cls, *, load_plugins: bool = True) -> ProfileRegistry:
        """Return a registry populated with built-in TI and EFR32 silicon profiles."""
        from wirespec.efr32 import EFR32_CHIPS
        from wirespec.sbl_f2 import TI_CHIPS_BY_NAME

        reg = cls()
        for name, ti_spec in TI_CHIPS_BY_NAME.items():
            reg.register(ti_spec, name=name)
        for name, efr_spec in EFR32_CHIPS.items():
            reg.register(efr_spec, name=name)
        if load_plugins:
            reg.load_entry_points(replace=True)
        return reg
