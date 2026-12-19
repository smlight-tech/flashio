# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Serial DTR/RTS and flip-flop (BSL2) bootloader reset strategies."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import os
import sys

from flashio._validation import require_non_negative_float
from flashio.errors import BootloaderEntryError, TransportError
from flashio.transport.base import ByteTransport, SerialControl

__all__ = [
    "ESP_USB_JTAG_VID_PID",
    "Bsl2Reset",
    "DtrRtsReset",
    "EspAutoReset",
    "EspClassicReset",
    "EspUsbJtagReset",
    "esp_reset_for_port",
]

ESP_USB_JTAG_VID_PID: tuple[int, int] = (0x303A, 0x1001)


_USB_RESET_ERRNOS: frozenset[int] = frozenset({errno.EPIPE, errno.ENODEV})


def _is_usb_reset_disconnect(err: TransportError | OSError) -> bool:
    """Return True if *err* represents an expected USB peripheral reset disconnect."""
    target: BaseException | None = err.__cause__ if isinstance(err, TransportError) else err
    if isinstance(target, BrokenPipeError):
        return True
    return isinstance(target, OSError) and target.errno in _USB_RESET_ERRNOS


async def _set_pins(
    transport: SerialControl,
    *,
    bsl: bool | None = None,
    reset: bool | None = None,
    inverted: bool = False,
) -> None:
    if inverted:
        await transport.set_lines(dtr=reset, rts=bsl)
    else:
        await transport.set_lines(dtr=bsl, rts=reset)


class DtrRtsReset:
    """Standard DTR/RTS serial pin toggle bootloader entry strategy."""

    name: str = "dtr_rts"

    def __init__(
        self,
        *,
        dtr_active_high: bool = False,
        inverted: bool = False,
        reset_delay_s: float = 0.05,
        hold_delay_s: float = 0.2,
        settle_delay_s: float = 0.1,
    ) -> None:
        self.dtr_active_high = dtr_active_high
        self.inverted = inverted
        self.reset_delay_s = require_non_negative_float(reset_delay_s, "reset_delay_s")
        self.hold_delay_s = require_non_negative_float(hold_delay_s, "hold_delay_s")
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")

    async def invoke(self, transport: ByteTransport) -> None:
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("DtrRtsReset requires a SerialControl-capable transport")

        bsl_assert = not self.dtr_active_high
        lines_released = False
        try:
            await _set_pins(transport, bsl=bsl_assert, reset=True, inverted=self.inverted)
            if self.reset_delay_s > 0:
                await asyncio.sleep(self.reset_delay_s)
            await _set_pins(transport, reset=False, inverted=self.inverted)
            if self.hold_delay_s > 0:
                await asyncio.sleep(self.hold_delay_s)
            await _set_pins(transport, bsl=not bsl_assert, inverted=self.inverted)
            lines_released = True
            if self.settle_delay_s > 0:
                await asyncio.sleep(self.settle_delay_s)
            await transport.clear_rx()
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"DTR/RTS bootloader reset failed: {err}") from err
        finally:
            if not lines_released:
                with contextlib.suppress(TransportError, OSError):
                    await _set_pins(transport, bsl=not bsl_assert, reset=False, inverted=self.inverted)


class Bsl2Reset:
    """Flip-flop (BSL2) DTR/RTS bootloader entry strategy."""

    name: str = "bsl2"

    def __init__(
        self,
        *,
        inverted: bool = False,
        pre_delay_s: float = 0.1,
        hold_delay_s: float = 0.2,
        settle_delay_s: float = 0.1,
    ) -> None:
        self.inverted = inverted
        self.pre_delay_s = require_non_negative_float(pre_delay_s, "pre_delay_s")
        self.hold_delay_s = require_non_negative_float(hold_delay_s, "hold_delay_s")
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")

    async def invoke(self, transport: ByteTransport) -> None:
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("Bsl2Reset requires a SerialControl-capable transport")

        lines_released = False
        try:
            await _set_pins(transport, bsl=False, reset=True, inverted=self.inverted)
            if self.pre_delay_s > 0:
                await asyncio.sleep(self.pre_delay_s)
            await _set_pins(transport, bsl=True, reset=False, inverted=self.inverted)
            if self.hold_delay_s > 0:
                await asyncio.sleep(self.hold_delay_s)
            await _set_pins(transport, bsl=False, inverted=self.inverted)
            lines_released = True
            if self.settle_delay_s > 0:
                await asyncio.sleep(self.settle_delay_s)
            await transport.clear_rx()
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"BSL2 flip-flop bootloader reset failed: {err}") from err
        finally:
            if not lines_released:
                with contextlib.suppress(TransportError, OSError):
                    await _set_pins(transport, bsl=False, reset=False, inverted=self.inverted)


class EspClassicReset:
    """Classic ESP32/ESP32-S3 DTR/RTS cross-coupled transistor bootloader entry sequence."""

    name: str = "esp_classic"

    def __init__(
        self,
        *,
        reset_delay_s: float = 0.1,
        hold_delay_s: float = 0.05,
        settle_delay_s: float = 0.05,
    ) -> None:
        self.reset_delay_s = require_non_negative_float(reset_delay_s, "reset_delay_s")
        self.hold_delay_s = require_non_negative_float(hold_delay_s, "hold_delay_s")
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")

    async def invoke(self, transport: ByteTransport) -> None:
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("EspClassicReset requires a SerialControl-capable transport")

        lines_released = False
        try:
            # Assert EN low (RTS=True, DTR=False) while IO0 stays high.
            await transport.set_lines(dtr=False, rts=True)
            if self.reset_delay_s > 0:
                await asyncio.sleep(self.reset_delay_s)
            # Release EN high while pulling IO0 low (DTR=True, RTS=False) to latch ROM download mode.
            await transport.set_lines(dtr=True, rts=False)
            if self.hold_delay_s > 0:
                await asyncio.sleep(self.hold_delay_s)
            # Release IO0 (DTR=False) once ROM bootloader has latched strapping pins.
            await transport.set_lines(dtr=False)
            lines_released = True
            if self.settle_delay_s > 0:
                await asyncio.sleep(self.settle_delay_s)
            await transport.clear_rx()
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"ESP classic bootloader reset failed: {err}") from err
        finally:
            if not lines_released:
                with contextlib.suppress(TransportError, OSError):
                    await transport.set_lines(rts=False)
                with contextlib.suppress(TransportError, OSError):
                    await transport.set_lines(dtr=False)


class EspUsbJtagReset:
    """Native Espressif USB-Serial/JTAG (``303A:1001``) bootloader entry and app reset.

    Unlike :class:`EspClassicReset` (external CP210x/CH340 NPN transistor
    pairs), native USB-Serial/JTAG asserts ``DTR=True`` *before* pulsing ``RTS=True``
    so the chip latches download mode instead of hard-resetting the USB peripheral
    mid-sequence.
    """

    name: str = "esp_usb_jtag"

    def __init__(
        self,
        *,
        idle_delay_s: float = 0.1,
        strap_delay_s: float = 0.1,
        reset_delay_s: float = 0.1,
        settle_delay_s: float = 0.1,
    ) -> None:
        self.idle_delay_s = require_non_negative_float(idle_delay_s, "idle_delay_s")
        self.strap_delay_s = require_non_negative_float(strap_delay_s, "strap_delay_s")
        self.reset_delay_s = require_non_negative_float(reset_delay_s, "reset_delay_s")
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")

    async def enter_bootloader(self, transport: ByteTransport) -> None:
        """Enter ROM download mode via the native ESP USB-Serial/JTAG line sequence."""
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("EspUsbJtagReset requires a SerialControl-capable transport")

        lines_released = False
        try:
            # 1. Deassert RTS *before* DTR so a freshly opened cdc_acm port (DTR=1, RTS=1)
            #    never drops DTR while RTS is still asserted (which resets the USB peripheral).
            await transport.set_lines(rts=False)
            await transport.set_lines(dtr=False)
            if self.idle_delay_s > 0:
                await asyncio.sleep(self.idle_delay_s)
            # 2. Assert IO0 low (DTR=True, RTS=False).
            await transport.set_lines(dtr=True)
            await transport.set_lines(rts=False)
            if self.strap_delay_s > 0:
                await asyncio.sleep(self.strap_delay_s)
            # 3. Latch RTS=True while DTR is high, then drop DTR while holding RTS=True.
            await transport.set_lines(rts=True)
            await transport.set_lines(dtr=False)
            await transport.set_lines(rts=True)
            if self.reset_delay_s > 0:
                await asyncio.sleep(self.reset_delay_s)
            # 4. Release reset so ROM samples IO0 low and enters download mode.
            await transport.set_lines(dtr=False)
            await transport.set_lines(rts=False)
            lines_released = True
            if self.settle_delay_s > 0:
                await asyncio.sleep(self.settle_delay_s)
            await transport.clear_rx()
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"ESP USB-Serial/JTAG bootloader reset failed: {err}") from err
        finally:
            if not lines_released:
                with contextlib.suppress(TransportError, OSError):
                    await transport.set_lines(rts=False)
                with contextlib.suppress(TransportError, OSError):
                    await transport.set_lines(dtr=False)

    async def invoke(self, transport: ByteTransport) -> None:
        """Invoke bootloader entry (implements :class:`~flashio.reset.ResetStrategy`)."""
        await self.enter_bootloader(transport)

    async def reset_to_app(self, transport: ByteTransport) -> None:
        """Hard-reset the chip out of ROM download mode back into application firmware."""
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("EspUsbJtagReset requires a SerialControl-capable transport")

        try:
            await transport.set_lines(dtr=False, rts=True)
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"ESP USB-Serial/JTAG app reset failed: {err}") from err

        if self.reset_delay_s > 0:
            await asyncio.sleep(self.reset_delay_s)
        # On native USB-Serial/JTAG, asserting RTS=True may reset the USB peripheral
        # immediately so releasing RTS can legitimately raise EPIPE/ENODEV.
        try:
            await transport.set_lines(dtr=False, rts=False)
        except (TransportError, OSError) as err:
            if not _is_usb_reset_disconnect(err):
                raise BootloaderEntryError(f"ESP USB-Serial/JTAG app reset failed: {err}") from err
        if self.settle_delay_s > 0:
            await asyncio.sleep(self.settle_delay_s)


def _port_matches(device: str, raw_port: str, resolved_port: str) -> bool:
    if device == raw_port or os.path.realpath(device) == resolved_port:
        return True
    if sys.platform == "win32":
        norm_dev = device.removeprefix("\\\\.\\").casefold()
        norm_port = raw_port.removeprefix("\\\\.\\").casefold()
        return norm_dev == norm_port
    else:
        return False


def esp_reset_for_port(
    port: str | os.PathLike[str],
    *,
    usb_jtag: EspUsbJtagReset | None = None,
    classic: EspClassicReset | None = None,
) -> EspUsbJtagReset | EspClassicReset:
    """Select :class:`EspUsbJtagReset` for Espressif ``303A:1001``, else :class:`EspClassicReset`."""
    raw_port = os.fspath(port)
    resolved_port = os.path.realpath(raw_port)
    try:
        from serial.tools import list_ports
    except ModuleNotFoundError:
        return classic if classic is not None else EspClassicReset()

    for info in list_ports.comports():
        device = getattr(info, "device", None)
        if not isinstance(device, str):
            continue
        if _port_matches(device, raw_port, resolved_port):
            if (getattr(info, "vid", None), getattr(info, "pid", None)) == ESP_USB_JTAG_VID_PID:
                return usb_jtag if usb_jtag is not None else EspUsbJtagReset()
            return classic if classic is not None else EspClassicReset()
    return classic if classic is not None else EspClassicReset()


def _extract_transport_port(transport: ByteTransport | None) -> str | None:
    current: object | None = transport
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        url = getattr(current, "url", None)
        if isinstance(url, str) and url:
            return url
        current = getattr(current, "inner", None)
    return None


class EspAutoReset:
    """Auto-select :class:`EspUsbJtagReset` (``303A:1001``) or :class:`EspClassicReset` per port."""

    name: str = "esp_auto"

    def __init__(
        self,
        port: str | os.PathLike[str] | None = None,
        *,
        usb_jtag: EspUsbJtagReset | None = None,
        classic: EspClassicReset | None = None,
    ) -> None:
        self._port = os.fspath(port) if port is not None else None
        self._usb_jtag = usb_jtag
        self._classic = classic

    def resolve(self, transport: ByteTransport | None = None) -> EspUsbJtagReset | EspClassicReset:
        """Resolve the concrete ESP reset strategy for the configured or transport port."""
        target_port = self._port if self._port is not None else _extract_transport_port(transport)
        if target_port is not None:
            return esp_reset_for_port(target_port, usb_jtag=self._usb_jtag, classic=self._classic)
        return self._classic if self._classic is not None else EspClassicReset()

    async def invoke(self, transport: ByteTransport) -> None:
        """Invoke the resolved ESP bootloader entry sequence."""
        await self.resolve(transport).invoke(transport)

    async def reset_to_app(self, transport: ByteTransport) -> None:
        """Hard-reset the ESP target back into application firmware."""
        strategy = self.resolve(transport)
        if isinstance(strategy, EspUsbJtagReset):
            await strategy.reset_to_app(transport)
            return
        if not isinstance(transport, SerialControl):
            raise BootloaderEntryError("EspAutoReset requires a SerialControl-capable transport")
        try:
            await transport.set_lines(dtr=False, rts=True)
            try:
                if strategy.reset_delay_s > 0:
                    await asyncio.sleep(strategy.reset_delay_s)
            finally:
                await transport.set_lines(dtr=False, rts=False)
            if strategy.settle_delay_s > 0:
                await asyncio.sleep(strategy.settle_delay_s)
        except (TransportError, OSError) as err:
            raise BootloaderEntryError(f"ESP app reset failed: {err}") from err
