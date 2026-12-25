# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Bootloader reset strategies."""

from __future__ import annotations

from .base import CallbackReset, FallbackReset, NoopReset, ResetStrategy
from .dtr_rts import (
    ESP_USB_JTAG_VID_PID,
    Bsl2Reset,
    DtrRtsReset,
    EspAutoReset,
    EspClassicReset,
    EspUsbJtagReset,
    esp_reset_for_port,
)
from .gpio import (
    SLZB07_GPIO_PATTERN,
    SLZB07_RESET_PATTERN,
    Cp210xReset,
    GpiodMultiChipReset,
    GpiodPatternReset,
    GpiodReset,
    GpioPattern,
    GpioStep,
    find_gpio_line_by_name,
    find_gpio_lines_by_name,
    find_gpiochip_by_label,
    find_gpiochip_for_serial_port,
    make_active_low_boot_pattern,
)
from .slzb_os import SlzbOsReset

__all__ = [
    "ESP_USB_JTAG_VID_PID",
    "SLZB07_GPIO_PATTERN",
    "SLZB07_RESET_PATTERN",
    "Bsl2Reset",
    "CallbackReset",
    "Cp210xReset",
    "DtrRtsReset",
    "EspAutoReset",
    "EspClassicReset",
    "EspUsbJtagReset",
    "FallbackReset",
    "GpioPattern",
    "GpioStep",
    "GpiodMultiChipReset",
    "GpiodPatternReset",
    "GpiodReset",
    "NoopReset",
    "ResetStrategy",
    "SlzbOsReset",
    "esp_reset_for_port",
    "find_gpio_line_by_name",
    "find_gpio_lines_by_name",
    "find_gpiochip_by_label",
    "find_gpiochip_for_serial_port",
    "make_active_low_boot_pattern",
    "reset_from_name",
]


def reset_from_name(name: str, *, port: str | None = None) -> ResetStrategy:
    """Resolve a canonical reset strategy preset name into a :class:`ResetStrategy` instance."""
    key = name.strip().lower()
    if key == "none":
        return NoopReset()
    if key == "dtr_rts":
        return DtrRtsReset(inverted=False)
    if key == "dtr_rts_inverted":
        return DtrRtsReset(inverted=True)
    if key == "esp_classic":
        return EspClassicReset()
    if key == "esp_usb_jtag":
        return EspUsbJtagReset()
    if key == "esp_auto":
        return EspAutoReset(port)
    raise ValueError(f"Unsupported reset strategy: {name!r}")
