# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Linux ``gpiod`` v2 GPIO pattern bootloader reset strategy."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import importlib
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from flashio._validation import require_non_negative_float, require_non_negative_int
from flashio.errors import BootloaderEntryError, TransportError
from flashio.reset._cp210x_win import execute_cp210x_win_patterns
from flashio.transport.base import ByteTransport

__all__ = [
    "SLZB07_GPIO_PATTERN",
    "SLZB07_RESET_PATTERN",
    "Cp210xReset",
    "GpioPattern",
    "GpioStep",
    "GpiodMultiChipReset",
    "GpiodPatternReset",
    "GpiodReset",
    "find_gpio_line_by_name",
    "find_gpio_lines_by_name",
    "find_gpiochip_by_label",
    "find_gpiochip_for_serial_port",
    "make_active_low_boot_pattern",
]

_GPIOCHIP_RE = re.compile(r"^gpiochip(\d+)$")


@dataclass(frozen=True)
class GpioStep:
    """Single pin transition step in a Linux ``gpiod`` bootloader sequence."""

    line: int
    value: bool
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        require_non_negative_int(self.line, "GPIO line")
        object.__setattr__(self, "delay_s", require_non_negative_float(self.delay_s, "delay_s"))


@dataclass(frozen=True)
class GpioPattern:
    """Simultaneous multi-pin transition step in a Linux ``gpiod`` bootloader sequence."""

    pins: Mapping[int, bool]
    delay_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.pins:
            raise ValueError("GpioPattern.pins must be non-empty")
        for line in self.pins:
            require_non_negative_int(line, "GPIO line")
        object.__setattr__(self, "delay_s", require_non_negative_float(self.delay_s, "delay_s"))
        if not isinstance(self.pins, MappingProxyType):
            object.__setattr__(self, "pins", MappingProxyType(dict(self.pins)))


def _normalize_steps(steps: Sequence[GpioStep | GpioPattern]) -> tuple[GpioPattern, ...]:
    if not steps:
        raise ValueError("GpiodPatternReset requires at least one GPIO step")
    normalized: list[GpioPattern] = []
    for step in steps:
        if isinstance(step, GpioStep):
            normalized.append(GpioPattern(pins={step.line: step.value}, delay_s=step.delay_s))
        else:
            normalized.append(GpioPattern(pins=dict(step.pins), delay_s=step.delay_s))
    all_lines = dict.fromkeys(line for pattern in normalized for line in pattern.pins)
    missing = [line for line in all_lines if line not in normalized[0].pins]
    if missing:
        raise ValueError(
            f"First GPIO step must specify explicit initial states for all referenced lines; missing: {missing}"
        )
    return tuple(normalized)


def _resolve_chip_path(chip: str) -> str:
    if not chip:
        raise ValueError("GPIO chip name or path must be non-empty")
    if os.path.isabs(chip) or chip.startswith("/"):
        return chip
    return f"/dev/{chip}"


def _is_windows() -> bool:
    return sys.platform == "win32"


def make_active_low_boot_pattern(
    reset_line: int,
    boot_line: int,
    *,
    step_delay_s: float = 0.1,
) -> tuple[GpioPattern, ...]:
    """Build the standard 4-step active-low ``(nRST, nBOOT)`` bootloader entry pattern."""
    require_non_negative_int(reset_line, "reset_line")
    require_non_negative_int(boot_line, "boot_line")
    if reset_line == boot_line:
        raise ValueError("reset_line and boot_line must be distinct GPIO lines")
    delay = require_non_negative_float(step_delay_s, "step_delay_s")
    return (
        GpioPattern(pins={reset_line: True, boot_line: True}, delay_s=delay),
        GpioPattern(pins={reset_line: False, boot_line: False}, delay_s=delay),
        GpioPattern(pins={reset_line: True, boot_line: False}, delay_s=delay),
        GpioPattern(pins={reset_line: True, boot_line: True}, delay_s=0.0),
    )


SLZB07_GPIO_PATTERN: tuple[GpioPattern, ...] = make_active_low_boot_pattern(4, 5, step_delay_s=0.1)
SLZB07_RESET_PATTERN: tuple[GpioPattern, ...] = (
    GpioPattern(pins={4: True, 5: True}, delay_s=0.05),
    GpioPattern(pins={4: False, 5: True}, delay_s=0.1),
    GpioPattern(pins={4: True, 5: True}, delay_s=0.0),
)


def find_gpio_line_by_name(
    line_name: str,
    *,
    dev_root: Path = Path("/dev"),
) -> tuple[str, int]:
    """Locate the unique ``(chip_path, offset)`` exposing a single named DTS GPIO line.

    Fails fast with :class:`~flashio.errors.BootloaderEntryError` if *line_name*
    is not found on any ``/dev/gpiochipN`` device or if multiple chips expose it.
    """
    if not line_name:
        raise ValueError("GPIO line name must be non-empty")
    chip_path, offsets = find_gpio_lines_by_name((line_name,), dev_root=dev_root)
    return chip_path, offsets[line_name]


def find_gpio_lines_by_name(
    names: Sequence[str],
    *,
    dev_root: Path = Path("/dev"),
) -> tuple[str, dict[str, int]]:
    """Locate a single ``/dev/gpiochipN`` exposing all named GPIO lines in *names*.

    Uses ``gpiod`` v2 ``Chip.line_offset_from_id(name)`` so board profiles stay
    resilient across Linux kernel versions where ``gpiochipN`` numbering shifts
    (for example SMHUB Linux 5.10 vs 6.18).
    """
    if not names:
        raise ValueError("At least one GPIO line name is required")
    for name in names:
        if not name:
            raise ValueError("GPIO line name must be non-empty")
    gpiod = _load_gpiod()
    if not hasattr(gpiod, "Chip"):
        raise BootloaderEntryError("gpiod.Chip is required to resolve GPIO lines by name")

    matches: list[tuple[str, dict[str, int]]] = []
    if dev_root.is_dir():
        for entry in sorted(dev_root.iterdir(), key=lambda p: p.name):
            if not _GPIOCHIP_RE.match(entry.name):
                continue
            chip_path = str(entry)
            try:
                with gpiod.Chip(chip_path) as chip:
                    resolved: dict[str, int] = {}
                    for name in names:
                        offset = chip.line_offset_from_id(name)
                        resolved[name] = int(offset)
                    matches.append((chip_path, resolved))
            except PermissionError as err:
                raise BootloaderEntryError(f"Permission denied accessing GPIO chip {chip_path!r}: {err}") from err
            except (OSError, ValueError, KeyError) as err:
                if isinstance(err, OSError) and err.errno in (errno.EACCES, errno.EPERM):
                    raise BootloaderEntryError(f"Permission denied accessing GPIO chip {chip_path!r}: {err}") from err
                continue

    if not matches:
        joined = ", ".join(repr(n) for n in names)
        raise BootloaderEntryError(f"No gpiochip under {dev_root} exposes GPIO lines {joined}")
    if len(matches) > 1:
        chips = ", ".join(path for path, _ in matches)
        joined = ", ".join(repr(n) for n in names)
        raise BootloaderEntryError(f"Multiple gpiochips ({chips}) expose GPIO lines {joined}")
    return matches[0]


def _load_gpiod() -> Any:
    try:
        gpiod = importlib.import_module("gpiod")
    except ModuleNotFoundError as err:
        raise BootloaderEntryError("gpiod is required for GPIO reset strategies; install 'flashio[gpio]'") from err

    if not hasattr(gpiod, "request_lines"):
        raise BootloaderEntryError(
            "gpiod v2 (with request_lines) is required for GPIO reset strategies; install 'flashio[gpio]'"
        )
    return gpiod


def _read_chip_label(gpiod: Any, chip_path: str) -> str | None:
    if not hasattr(gpiod, "Chip"):
        return None
    with gpiod.Chip(chip_path) as chip:
        info = chip.get_info()
        label = getattr(info, "label", None)
        return str(label) if label is not None else None


def find_gpiochip_for_serial_port(
    port: str | os.PathLike[str],
    *,
    sysfs_root: Path = Path("/sys"),
    dev_root: Path = Path("/dev"),
) -> str:
    """Resolve the Linux ``/dev/gpiochipN`` attached to the same USB interface as *port*.

    Follows symlinks such as ``/dev/serial/by-id/...`` to the underlying ``ttyUSB*``
    device and locates the sibling ``gpiochipN`` character device created by the
    same USB interface (for example, the Linux ``cp210x`` driver on SLZB-07x sticks).
    """
    port_str = os.fspath(port)
    if not port_str:
        raise BootloaderEntryError("Serial port path must be non-empty")

    resolved = Path(port_str).resolve()
    tty_name = resolved.name
    tty_dev_link = sysfs_root / "class" / "tty" / tty_name / "device"
    if not tty_dev_link.exists():
        raise BootloaderEntryError(f"No sysfs tty device found for serial port {port_str!r} ({tty_dev_link})")

    tty_dev_dir = tty_dev_link.resolve()
    search_dirs = (tty_dev_dir.parent, tty_dev_dir)
    matches: list[str] = []
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir(), key=lambda p: p.name):
            if _GPIOCHIP_RE.match(entry.name):
                dev_path = dev_root / entry.name
                if dev_path.exists():
                    matches.append(str(dev_path))
        if matches:
            break

    if not matches:
        raise BootloaderEntryError(f"No gpiochip device associated with serial port {port_str!r} under {tty_dev_dir}")
    if len(matches) > 1:
        raise BootloaderEntryError(
            f"Multiple gpiochip devices ({', '.join(matches)}) associated with serial port {port_str!r}"
        )
    return matches[0]


def find_gpiochip_by_label(
    label: str,
    *,
    dev_root: Path = Path("/dev"),
) -> str:
    """Find the unique ``/dev/gpiochipN`` whose ``gpiod`` chip label equals *label*.

    Fails fast if zero or multiple matching chips are present so the wrong USB
    adapter is never toggled when multiple devices are attached.
    """
    if not label:
        raise ValueError("GPIO chip label must be non-empty")
    gpiod = _load_gpiod()
    if not hasattr(gpiod, "Chip"):
        raise BootloaderEntryError("gpiod.Chip is required to look up GPIO chips by label")

    matches: list[str] = []
    if dev_root.is_dir():
        for entry in sorted(dev_root.iterdir(), key=lambda p: p.name):
            if not _GPIOCHIP_RE.match(entry.name):
                continue
            chip_path = str(entry)
            try:
                chip_label = _read_chip_label(gpiod, chip_path)
            except PermissionError as err:
                raise BootloaderEntryError(f"Permission denied accessing GPIO chip {chip_path!r}: {err}") from err
            except OSError as err:
                if err.errno in (errno.EACCES, errno.EPERM):
                    raise BootloaderEntryError(f"Permission denied accessing GPIO chip {chip_path!r}: {err}") from err
                continue
            if chip_label == label:
                matches.append(chip_path)

    if not matches:
        raise BootloaderEntryError(f"No {label!r} gpiochip device found under {dev_root}")
    if len(matches) > 1:
        raise BootloaderEntryError(
            f"Multiple {label!r} gpiochip devices found ({', '.join(matches)}); specify port or chip to disambiguate"
        )
    return matches[0]


def _extract_transport_port(transport: ByteTransport, *, windows: bool = False) -> str | None:
    current: object = transport
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        url = getattr(current, "url", None)
        if isinstance(url, str) and url:
            if windows:
                if "://" not in url:
                    return url
            elif url.startswith("/"):
                return url
        inner = getattr(current, "inner", None)
        if inner is None:
            break
        current = inner
    return None


def _open_gpiod_request(
    gpiod: Any,
    chip_path: str,
    first_pins: Mapping[int, bool],
    consumer: str,
) -> Any:
    line_config = {
        line: gpiod.LineSettings(
            direction=gpiod.line.Direction.OUTPUT,
            output_value=gpiod.line.Value(bool(state)),
        )
        for line, state in first_pins.items()
    }
    request = gpiod.request_lines(path=chip_path, consumer=consumer, config=line_config)
    return request.__enter__()


def _release_gpiod_request(gpiod: Any, request: Any, lines: tuple[int, ...], *, release_as_input: bool) -> None:
    try:
        if release_as_input and hasattr(request, "reconfigure_lines") and hasattr(gpiod.line.Direction, "INPUT"):
            with contextlib.suppress(OSError):
                request.reconfigure_lines(
                    {line: gpiod.LineSettings(direction=gpiod.line.Direction.INPUT) for line in lines}
                )
    finally:
        request.__exit__(None, None, None)


async def _execute_gpiod_patterns(
    gpiod: Any,
    chip_path: str,
    patterns: tuple[GpioPattern, ...],
    transport: ByteTransport,
    *,
    consumer: str,
    settle_delay_s: float,
    release_as_input: bool,
) -> None:
    all_lines = tuple(patterns[0].pins.keys())
    request: Any = None
    try:
        try:
            request = await asyncio.to_thread(
                _open_gpiod_request,
                gpiod,
                chip_path,
                patterns[0].pins,
                consumer,
            )
            if patterns[0].delay_s > 0:
                await asyncio.sleep(patterns[0].delay_s)
            for pattern in patterns[1:]:
                values = {line: gpiod.line.Value(bool(state)) for line, state in pattern.pins.items()}
                await asyncio.to_thread(request.set_values, values)
                if pattern.delay_s > 0:
                    await asyncio.sleep(pattern.delay_s)
        finally:
            if request is not None:
                await asyncio.to_thread(
                    _release_gpiod_request,
                    gpiod,
                    request,
                    all_lines,
                    release_as_input=release_as_input,
                )

        if settle_delay_s > 0:
            await asyncio.sleep(settle_delay_s)
        await transport.clear_rx()
    except (OSError, ValueError, TransportError) as err:
        raise BootloaderEntryError(f"GPIO bootloader reset on {chip_path!r} failed: {err}") from err


class GpiodPatternReset:
    """Linux ``gpiod`` v2 GPIO pattern bootloader entry strategy."""

    name: str = "gpiod"

    def __init__(
        self,
        chip: str,
        steps: Sequence[GpioStep | GpioPattern],
        *,
        consumer: str = "flashio",
        settle_delay_s: float = 0.1,
        release_as_input: bool = True,
    ) -> None:
        if not chip:
            raise ValueError("GPIO chip name or path must be non-empty")
        self.chip = chip
        self.steps = tuple(steps)
        self._patterns = _normalize_steps(steps)
        self.consumer = consumer
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")
        self.release_as_input = release_as_input

    async def invoke(self, transport: ByteTransport) -> None:
        gpiod = _load_gpiod()
        chip_path = _resolve_chip_path(self.chip)
        await _execute_gpiod_patterns(
            gpiod,
            chip_path,
            self._patterns,
            transport,
            consumer=self.consumer,
            settle_delay_s=self.settle_delay_s,
            release_as_input=self.release_as_input,
        )


class Cp210xReset:
    """CP2102N/CP210x USB-to-UART GPIO bootloader reset strategy (e.g. SLZB-07x).

    Resolves the exact Linux ``/dev/gpiochipN`` belonging to the USB interface of
    the serial port being flashed (from *port* or automatically from
    :class:`~flashio.transport.serial.SerialTransport`), ensuring that only the
    target stick is toggled when multiple CP210x adapters are connected.
    """

    name: str = "cp210x_gpio"

    def __init__(
        self,
        *,
        port: str | os.PathLike[str] | None = None,
        chip: str | None = None,
        steps: Sequence[GpioStep | GpioPattern] = SLZB07_GPIO_PATTERN,
        chip_label: str = "cp210x",
        consumer: str = "flashio",
        settle_delay_s: float = 0.1,
        release_as_input: bool = True,
        dll_path: str | os.PathLike[str] | None = None,
        sysfs_root: Path = Path("/sys"),
        dev_root: Path = Path("/dev"),
    ) -> None:
        if chip is not None and not chip:
            raise ValueError("GPIO chip name or path must be non-empty")
        if port is not None and not os.fspath(port):
            raise ValueError("Serial port path must be non-empty")
        if dll_path is not None and not os.fspath(dll_path):
            raise ValueError("CP210x runtime DLL path must be non-empty")
        if not chip_label:
            raise ValueError("GPIO chip label must be non-empty")
        self.port = os.fspath(port) if port is not None else None
        self.chip = chip
        self.steps = tuple(steps)
        self._patterns = _normalize_steps(steps)
        self.chip_label = chip_label
        self.consumer = consumer
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")
        self.release_as_input = release_as_input
        self.dll_path = os.fspath(dll_path) if dll_path is not None else None
        self._sysfs_root = sysfs_root
        self._dev_root = dev_root

    @classmethod
    def slzb07(
        cls,
        *,
        port: str | os.PathLike[str] | None = None,
        chip: str | None = None,
        settle_delay_s: float = 0.1,
        dll_path: str | os.PathLike[str] | None = None,
    ) -> Cp210xReset:
        """Return a CP2102N GPIO reset strategy configured for SLZB-07x sticks."""
        return cls(
            port=port,
            chip=chip,
            steps=SLZB07_GPIO_PATTERN,
            settle_delay_s=settle_delay_s,
            dll_path=dll_path,
        )

    def _resolve_target_chip(self, gpiod: Any, transport: ByteTransport) -> str:
        if self.chip is not None:
            return _resolve_chip_path(self.chip)

        port = self.port if self.port is not None else _extract_transport_port(transport)
        if port is not None:
            chip_path = find_gpiochip_for_serial_port(
                port,
                sysfs_root=self._sysfs_root,
                dev_root=self._dev_root,
            )
            try:
                actual_label = _read_chip_label(gpiod, chip_path)
            except OSError as err:
                raise BootloaderEntryError(f"Failed to inspect GPIO chip {chip_path!r}: {err}") from err
            if actual_label is not None and actual_label != self.chip_label:
                raise BootloaderEntryError(
                    f"GPIO chip {chip_path!r} for serial port {port!r} has label {actual_label!r}, "
                    f"expected {self.chip_label!r}"
                )
            return chip_path

        return find_gpiochip_by_label(self.chip_label, dev_root=self._dev_root)

    async def invoke(self, transport: ByteTransport) -> None:
        if _is_windows():
            port = self.port if self.port is not None else _extract_transport_port(transport, windows=True)
            await execute_cp210x_win_patterns(
                self._patterns,
                transport,
                port=port,
                dll_path=self.dll_path,
                settle_delay_s=self.settle_delay_s,
            )
            return

        gpiod = _load_gpiod()
        chip_path = await asyncio.to_thread(self._resolve_target_chip, gpiod, transport)
        await _execute_gpiod_patterns(
            gpiod,
            chip_path,
            self._patterns,
            transport,
            consumer=self.consumer,
            settle_delay_s=self.settle_delay_s,
            release_as_input=self.release_as_input,
        )


class GpiodReset:
    """Linux ``gpiod`` v2 active-low bootloader reset resolved by DTS line names.

    Resolves *reset_line_name* and *boot_line_name* (e.g. ``"cc_rst"`` and
    ``"cc_flsh"``) at invocation time so board profiles work regardless of
    kernel ``gpiochipN`` numbering.
    """

    name: str = "gpiod_named"

    def __init__(
        self,
        reset_line_name: str,
        boot_line_name: str,
        *,
        step_delay_s: float = 0.1,
        consumer: str = "flashio",
        settle_delay_s: float = 0.1,
        release_as_input: bool = True,
        dev_root: Path = Path("/dev"),
    ) -> None:
        if not reset_line_name:
            raise ValueError("reset_line_name must be non-empty")
        if not boot_line_name:
            raise ValueError("boot_line_name must be non-empty")
        if reset_line_name == boot_line_name:
            raise ValueError("reset_line_name and boot_line_name must be distinct")
        self.reset_line_name = reset_line_name
        self.boot_line_name = boot_line_name
        self.step_delay_s = require_non_negative_float(step_delay_s, "step_delay_s")
        self.consumer = consumer
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")
        self.release_as_input = release_as_input
        self._dev_root = dev_root

    async def invoke(self, transport: ByteTransport) -> None:
        gpiod = _load_gpiod()
        chip_path, offsets = await asyncio.to_thread(
            find_gpio_lines_by_name,
            (self.reset_line_name, self.boot_line_name),
            dev_root=self._dev_root,
        )
        patterns = make_active_low_boot_pattern(
            offsets[self.reset_line_name],
            offsets[self.boot_line_name],
            step_delay_s=self.step_delay_s,
        )
        await _execute_gpiod_patterns(
            gpiod,
            chip_path,
            patterns,
            transport,
            consumer=self.consumer,
            settle_delay_s=self.settle_delay_s,
            release_as_input=self.release_as_input,
        )


def _validate_multi_chip_line_spec(spec: str | tuple[str, int], label: str) -> str | tuple[str, int]:
    if isinstance(spec, str):
        if not spec:
            raise ValueError(f"{label} must be non-empty")
        return spec
    if isinstance(spec, tuple) and len(spec) == 2:
        chip, offset = spec
        if not isinstance(chip, str) or not chip:
            raise ValueError(f"{label} chip name or path must be a non-empty string")
        require_non_negative_int(offset, f"{label} line")
        return (_resolve_chip_path(chip), offset)
    raise ValueError(f"{label} must be a non-empty line name or a (chip, line) pair")


def _group_multi_chip_pins(
    reset_target: tuple[str, int],
    boot_target: tuple[str, int],
    reset_val: bool,
    boot_val: bool,
) -> dict[str, dict[int, bool]]:
    grouped: dict[str, dict[int, bool]] = {reset_target[0]: {reset_target[1]: reset_val}}
    grouped.setdefault(boot_target[0], {})[boot_target[1]] = boot_val
    return grouped


def _release_gpiod_requests(
    gpiod: Any,
    opened: Sequence[tuple[str, Any, tuple[int, ...]]],
    *,
    release_as_input: bool,
) -> OSError | None:
    first_error: OSError | None = None
    for _chip_path, request, lines in reversed(opened):
        try:
            _release_gpiod_request(gpiod, request, lines, release_as_input=release_as_input)
        except OSError as err:
            if first_error is None:
                first_error = err
    return first_error


class GpiodMultiChipReset:
    """Linux ``gpiod`` v2 active-low bootloader reset across one or two GPIO chips.

    Accepts either DTS line names (resolved independently across ``/dev/gpiochip*``
    via :func:`find_gpio_line_by_name`) or explicit ``(chip, line)`` pairs for
    *reset_line* and *boot_line*.
    """

    name: str = "gpiod_multi"

    def __init__(
        self,
        reset_line: str | tuple[str, int],
        boot_line: str | tuple[str, int],
        *,
        step_delay_s: float = 0.1,
        consumer: str = "flashio",
        settle_delay_s: float = 0.1,
        release_as_input: bool = True,
        dev_root: Path = Path("/dev"),
    ) -> None:
        normalized_reset = _validate_multi_chip_line_spec(reset_line, "reset_line")
        normalized_boot = _validate_multi_chip_line_spec(boot_line, "boot_line")
        if normalized_reset == normalized_boot:
            raise ValueError("reset_line and boot_line must be distinct GPIO lines")
        self.reset_line = reset_line
        self.boot_line = boot_line
        self.step_delay_s = require_non_negative_float(step_delay_s, "step_delay_s")
        self.consumer = consumer
        self.settle_delay_s = require_non_negative_float(settle_delay_s, "settle_delay_s")
        self.release_as_input = release_as_input
        self._dev_root = dev_root

    def _resolve_line(self, spec: str | tuple[str, int]) -> tuple[str, int]:
        if isinstance(spec, str):
            return find_gpio_line_by_name(spec, dev_root=self._dev_root)
        chip, offset = spec
        return (_resolve_chip_path(chip), offset)

    async def invoke(self, transport: ByteTransport) -> None:
        gpiod = _load_gpiod()
        reset_target, boot_target = await asyncio.to_thread(
            lambda: (self._resolve_line(self.reset_line), self._resolve_line(self.boot_line))
        )
        if reset_target == boot_target:
            raise BootloaderEntryError(
                f"reset_line and boot_line resolved to the same GPIO line: {reset_target[0]}:{reset_target[1]}"
            )

        steps: tuple[tuple[bool, bool, float], ...] = (
            (True, True, self.step_delay_s),
            (False, False, self.step_delay_s),
            (True, False, self.step_delay_s),
            (True, True, 0.0),
        )
        opened: list[tuple[str, Any, tuple[int, ...]]] = []
        try:
            try:
                first_grouped = _group_multi_chip_pins(reset_target, boot_target, steps[0][0], steps[0][1])
                for chip_path, pins in first_grouped.items():
                    request = await asyncio.to_thread(
                        _open_gpiod_request,
                        gpiod,
                        chip_path,
                        pins,
                        self.consumer,
                    )
                    opened.append((chip_path, request, tuple(pins.keys())))
                if steps[0][2] > 0:
                    await asyncio.sleep(steps[0][2])

                for reset_val, boot_val, delay_s in steps[1:]:
                    grouped = _group_multi_chip_pins(reset_target, boot_target, reset_val, boot_val)
                    for chip_path, request, _lines in opened:
                        values = {line: gpiod.line.Value(bool(state)) for line, state in grouped[chip_path].items()}
                        await asyncio.to_thread(request.set_values, values)
                    if delay_s > 0:
                        await asyncio.sleep(delay_s)
            finally:
                if opened:
                    release_err = await asyncio.to_thread(
                        _release_gpiod_requests,
                        gpiod,
                        opened,
                        release_as_input=self.release_as_input,
                    )
                    if release_err is not None and sys.exc_info()[0] is None:
                        raise release_err

            if self.settle_delay_s > 0:
                await asyncio.sleep(self.settle_delay_s)
            await transport.clear_rx()
        except (OSError, ValueError, TransportError) as err:
            chips = ", ".join(dict.fromkeys((reset_target[0], boot_target[0])))
            raise BootloaderEntryError(f"GPIO bootloader reset on {chips} failed: {err}") from err
