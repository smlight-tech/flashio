# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for DTR/RTS, BSL2 flip-flop, and Linux gpiod bootloader reset strategies."""

from __future__ import annotations

import asyncio
import errno
import sys
import types
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from wirespec import FirmwareFormat

from flashio import (
    ESP_USB_JTAG_VID_PID,
    SLZB07_GPIO_PATTERN,
    SMHUB_CC_PROFILE,
    SMHUB_EFR_PROFILE,
    SMHUB_PROFILES,
    SMHUB_USER_PROFILE,
    AppInfo,
    BackendRegistry,
    BoardProfile,
    BootloaderEntryError,
    Bsl2Reset,
    CallbackReset,
    Cp210xReset,
    DtrRtsReset,
    EspAutoReset,
    EspClassicReset,
    EspUsbJtagReset,
    FallbackReset,
    FirmwareImage,
    FlashSession,
    GpiodPatternReset,
    GpiodReset,
    GpioPattern,
    GpioStep,
    MemoryTransport,
    ProbeRegistry,
    ResetStrategy,
    SerialTransport,
    TargetInfo,
    TcpTransport,
    TransportError,
    WireTapTransport,
    esp_reset_for_port,
    find_gpio_lines_by_name,
    find_gpiochip_by_label,
    find_gpiochip_for_serial_port,
    make_active_low_boot_pattern,
)
from flashio.reset import GpiodMultiChipReset, find_gpio_line_by_name
from flashio.transport.base import ByteTransport


class _RecordingSerialTransport(MemoryTransport):
    """MemoryTransport recording exact interleaved set_lines/clear_rx events."""

    def __init__(
        self,
        events: list[tuple[Any, ...]],
        *,
        fail_on_call: int | None = None,
        fail_exc: Exception | None = None,
    ) -> None:
        super().__init__()
        self._events = events
        self._fail_on_call = fail_on_call
        self._fail_exc = fail_exc
        self._line_calls = 0

    async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
        self._line_calls += 1
        self._events.append(("set_lines", dtr, rts))
        if self._fail_on_call is not None and self._line_calls == self._fail_on_call:
            assert self._fail_exc is not None
            raise self._fail_exc
        await super().set_lines(dtr=dtr, rts=rts)

    async def clear_rx(self) -> None:
        self._events.append(("clear_rx",))
        await super().clear_rx()


async def test_dtr_rts_reset_interleaved_ordering_all_modes(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[Any, ...]] = []

    async def _fake_sleep(delay: float) -> None:
        events.append(("sleep", delay))

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    # Standard: DTR=BSL (active low -> True asserts), RTS=RESET.
    events.clear()
    async with _RecordingSerialTransport(events) as tx:
        tx.feed_rx(b"stale-boot-garbage")
        strategy = DtrRtsReset(reset_delay_s=0.05, hold_delay_s=0.2, settle_delay_s=0.1)
        await strategy.invoke(tx)
        assert events == [
            ("set_lines", True, True),
            ("sleep", 0.05),
            ("set_lines", None, False),
            ("sleep", 0.2),
            ("set_lines", False, None),
            ("sleep", 0.1),
            ("clear_rx",),
        ]
        with pytest.raises(TimeoutError):
            await tx.read(1, timeout=0.01)

    # Active-high BSL: DTR=False asserts BSL, DTR=True releases.
    events.clear()
    async with _RecordingSerialTransport(events) as tx:
        strategy = DtrRtsReset(
            dtr_active_high=True,
            reset_delay_s=0.05,
            hold_delay_s=0.2,
            settle_delay_s=0.1,
        )
        await strategy.invoke(tx)
        assert events == [
            ("set_lines", False, True),
            ("sleep", 0.05),
            ("set_lines", None, False),
            ("sleep", 0.2),
            ("set_lines", True, None),
            ("sleep", 0.1),
            ("clear_rx",),
        ]

    # Inverted pins: RTS=BSL, DTR=RESET.
    events.clear()
    async with _RecordingSerialTransport(events) as tx:
        strategy = DtrRtsReset(
            inverted=True,
            reset_delay_s=0.05,
            hold_delay_s=0.2,
            settle_delay_s=0.1,
        )
        await strategy.invoke(tx)
        assert events == [
            ("set_lines", True, True),
            ("sleep", 0.05),
            ("set_lines", False, None),
            ("sleep", 0.2),
            ("set_lines", None, False),
            ("sleep", 0.1),
            ("clear_rx",),
        ]


async def test_bsl2_flip_flop_reset_interleaved_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[Any, ...]] = []

    async def _fake_sleep(delay: float) -> None:
        events.append(("sleep", delay))

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    events.clear()
    async with _RecordingSerialTransport(events) as tx:
        tx.feed_rx(b"junk")
        strategy = Bsl2Reset(pre_delay_s=0.1, hold_delay_s=0.2, settle_delay_s=0.1)
        await strategy.invoke(tx)
        assert events == [
            ("set_lines", False, True),
            ("sleep", 0.1),
            ("set_lines", True, False),
            ("sleep", 0.2),
            ("set_lines", False, None),
            ("sleep", 0.1),
            ("clear_rx",),
        ]
        with pytest.raises(TimeoutError):
            await tx.read(1, timeout=0.01)

    events.clear()
    async with _RecordingSerialTransport(events) as tx:
        strategy = Bsl2Reset(inverted=True, pre_delay_s=0.1, hold_delay_s=0.2, settle_delay_s=0.1)
        await strategy.invoke(tx)
        assert events == [
            ("set_lines", True, False),
            ("sleep", 0.1),
            ("set_lines", False, True),
            ("sleep", 0.2),
            ("set_lines", None, False),
            ("sleep", 0.1),
            ("clear_rx",),
        ]


async def test_dtr_rts_and_bsl2_mid_sequence_errors_map_to_bootloader_entry_error() -> None:
    assert DtrRtsReset().reset_delay_s == 0.05

    for exc in (TransportError("line write failed"), OSError("TIOCMSET failed")):
        events: list[tuple[Any, ...]] = []
        async with _RecordingSerialTransport(events, fail_on_call=2, fail_exc=exc) as tx:
            with pytest.raises(BootloaderEntryError, match="DTR/RTS bootloader reset failed"):
                await DtrRtsReset(reset_delay_s=0.0, hold_delay_s=0.0, settle_delay_s=0.0).invoke(tx)
            # finally block releases BSL and RESET lines after mid-sequence error.
            assert events[-1] == ("set_lines", False, False)

        events = []
        async with _RecordingSerialTransport(events, fail_on_call=2, fail_exc=exc) as tx:
            with pytest.raises(BootloaderEntryError, match="BSL2 flip-flop bootloader reset failed"):
                await Bsl2Reset(pre_delay_s=0.0, hold_delay_s=0.0, settle_delay_s=0.0).invoke(tx)
            assert events[-1] == ("set_lines", False, False)


async def test_dtr_rts_and_bsl2_cancellation_releases_lines() -> None:
    events: list[tuple[Any, ...]] = []
    async with _RecordingSerialTransport(events) as tx:
        strategy = DtrRtsReset(reset_delay_s=10.0, hold_delay_s=0.0, settle_delay_s=0.0)
        task = asyncio.create_task(strategy.invoke(tx))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events[-1] == ("set_lines", False, False)

    events.clear()
    async with _RecordingSerialTransport(events) as tx:
        task = asyncio.create_task(Bsl2Reset(pre_delay_s=10.0, hold_delay_s=0.0, settle_delay_s=0.0).invoke(tx))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events[-1] == ("set_lines", False, False)


async def test_dtr_rts_and_bsl2_reject_non_serial_transport_and_bad_delays() -> None:
    tcp = TcpTransport("127.0.0.1", 6638)
    with pytest.raises(BootloaderEntryError, match="SerialControl"):
        await DtrRtsReset(hold_delay_s=0.0, settle_delay_s=0.0).invoke(tcp)
    with pytest.raises(BootloaderEntryError, match="SerialControl"):
        await Bsl2Reset(pre_delay_s=0.0, hold_delay_s=0.0, settle_delay_s=0.0).invoke(tcp)

    with pytest.raises(ValueError, match="hold_delay_s"):
        DtrRtsReset(hold_delay_s=-0.1)
    with pytest.raises(ValueError, match="pre_delay_s"):
        Bsl2Reset(pre_delay_s=True)


def _make_fake_gpiod(recorded: dict[str, Any], *, fail_os_error: bool = False) -> types.ModuleType:
    line_ns = types.SimpleNamespace(
        Direction=types.SimpleNamespace(OUTPUT="OUTPUT"),
        Value=lambda v: "ACTIVE" if v else "INACTIVE",
    )

    class _LineSettings:
        def __init__(self, *, direction: str, output_value: str) -> None:
            self.direction = direction
            self.output_value = output_value

    class _Request:
        def __enter__(self) -> _Request:
            return self

        def __exit__(self, *_exc: object) -> None:
            recorded["closed"] = True

        def set_values(self, values: Mapping[int, str]) -> None:
            recorded.setdefault("updates", []).append(dict(values))

    def _request_lines(*, path: str, consumer: str, config: Mapping[int, _LineSettings]) -> _Request:
        if fail_os_error:
            raise OSError("No such device")
        recorded["path"] = path
        recorded["consumer"] = consumer
        recorded["initial"] = {pin: (cfg.direction, cfg.output_value) for pin, cfg in config.items()}
        return _Request()

    class _FakeGpiodModule(types.ModuleType):
        line = line_ns
        LineSettings = _LineSettings
        request_lines = staticmethod(_request_lines)

    return _FakeGpiodModule("gpiod")


async def test_gpiod_reset_strategy_executes_patterns_and_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    recorded: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod(recorded))

    steps = (
        GpioPattern(pins={11: True, 12: True}, delay_s=0.0),
        GpioPattern(pins={11: False, 12: False}, delay_s=0.0),
        GpioStep(line=11, value=True, delay_s=0.0),
        GpioStep(line=12, value=True, delay_s=0.0),
    )
    strategy = GpiodPatternReset("gpiochip2", steps, consumer="test-flashio", settle_delay_s=0.0)

    async with MemoryTransport() as tx:
        tx.feed_rx(b"noise")
        await strategy.invoke(tx)
        with pytest.raises(TimeoutError):
            await tx.read(1, timeout=0.01)

    assert recorded["path"] == "/dev/gpiochip2"
    assert recorded["consumer"] == "test-flashio"
    assert recorded["initial"] == {11: ("OUTPUT", "ACTIVE"), 12: ("OUTPUT", "ACTIVE")}
    assert recorded["updates"] == [
        {11: "INACTIVE", 12: "INACTIVE"},
        {11: "ACTIVE"},
        {12: "ACTIVE"},
    ]
    assert recorded["closed"] is True


async def test_gpiod_reset_strategy_errors_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    # Missing gpiod dependency -> BootloaderEntryError.
    monkeypatch.setitem(sys.modules, "gpiod", None)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="flashio\\[gpio\\]"):
            await GpiodPatternReset("/dev/gpiochip1", [GpioStep(11, True)], settle_delay_s=0.0).invoke(tx)

    # gpiod v1 (lacking request_lines) -> BootloaderEntryError.
    monkeypatch.setitem(sys.modules, "gpiod", types.ModuleType("gpiod"))
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="gpiod v2"):
            await GpiodPatternReset("/dev/gpiochip1", [GpioStep(11, True)], settle_delay_s=0.0).invoke(tx)

    # OSError from gpiod -> BootloaderEntryError.
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod({}, fail_os_error=True))
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="/dev/gpiochip9"):
            await GpiodPatternReset("/dev/gpiochip9", [GpioStep(11, True)], settle_delay_s=0.0).invoke(tx)

    # Inter-step delays are driven by cancellable asyncio.sleep and release the GPIO request on cancel.
    cancel_recorded: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod(cancel_recorded))
    async with MemoryTransport() as tx:
        strategy = GpiodPatternReset(
            "gpiochip2",
            [
                GpioPattern(pins={11: True, 12: True}, delay_s=10.0),
                GpioPattern(pins={11: False, 12: False}, delay_s=0.0),
            ],
            settle_delay_s=0.0,
        )
        task = asyncio.create_task(strategy.invoke(tx))
        async with asyncio.timeout(1.0):
            while "initial" not in cancel_recorded:
                await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancel_recorded["closed"] is True

    # Constructor validation.
    with pytest.raises(ValueError, match="non-empty"):
        GpiodPatternReset("", [GpioStep(11, True)])
    with pytest.raises(ValueError, match="at least one"):
        GpiodPatternReset("gpiochip0", [])
    with pytest.raises(ValueError, match="explicit initial states"):
        GpiodPatternReset("gpiochip0", [GpioStep(11, True), GpioStep(12, True)])
    with pytest.raises(ValueError, match="GPIO line"):
        GpioStep(-1, True)
    with pytest.raises(ValueError, match="non-empty"):
        GpioPattern({})


def _make_fake_gpiod_with_chips(
    recorded: dict[str, Any],
    chip_labels: Mapping[str, str],
    *,
    fail_label_paths: set[str] | None = None,
    fail_set_values_on_call: int | None = None,
    fail_set_values_exc: Exception | None = None,
) -> types.ModuleType:
    line_ns = types.SimpleNamespace(
        Direction=types.SimpleNamespace(OUTPUT="OUTPUT", INPUT="INPUT"),
        Value=lambda v: "ACTIVE" if v else "INACTIVE",
    )

    class _LineSettings:
        def __init__(self, *, direction: str, output_value: str | None = None) -> None:
            self.direction = direction
            self.output_value = output_value

    class _Chip:
        def __init__(self, path: str) -> None:
            self._path = path

        def __enter__(self) -> _Chip:
            if fail_label_paths and self._path in fail_label_paths:
                raise OSError(f"Cannot open {self._path}")
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def get_info(self) -> Any:
            if self._path not in chip_labels:
                raise OSError(f"Unknown chip {self._path}")
            return types.SimpleNamespace(label=chip_labels[self._path])

    class _Request:
        def __init__(self) -> None:
            self._set_calls = 0

        def __enter__(self) -> _Request:
            return self

        def __exit__(self, *_exc: object) -> None:
            recorded["closed"] = True

        def set_values(self, values: Mapping[int, str]) -> None:
            self._set_calls += 1
            if fail_set_values_on_call is not None and self._set_calls == fail_set_values_on_call:
                raise (fail_set_values_exc if fail_set_values_exc is not None else OSError(errno.EIO, "i/o error"))
            recorded.setdefault("updates", []).append(dict(values))

        def reconfigure_lines(self, config: Mapping[int, _LineSettings]) -> None:
            recorded["reconfigured"] = {pin: cfg.direction for pin, cfg in config.items()}

    def _request_lines(*, path: str, consumer: str, config: Mapping[int, _LineSettings]) -> _Request:
        recorded["path"] = path
        recorded["consumer"] = consumer
        recorded["initial"] = {pin: (cfg.direction, cfg.output_value) for pin, cfg in config.items()}
        return _Request()

    class _FakeGpiodModule(types.ModuleType):
        line = line_ns
        LineSettings = _LineSettings
        Chip = _Chip
        request_lines = staticmethod(_request_lines)

    return _FakeGpiodModule("gpiod")


def _build_fake_cp210x_sysfs(
    tmp_path: Path,
    sticks: list[tuple[str, str, str]],
) -> tuple[Path, Path, dict[str, Path]]:
    """Build synthetic /sys and /dev trees for multiple CP2102N sticks.

    Each entry in *sticks* is ``(tty_name, by_id_name, gpiochip_name)``.
    """
    sysfs = tmp_path / "sys"
    dev = tmp_path / "dev"
    by_id_dir = dev / "serial" / "by-id"
    by_id_dir.mkdir(parents=True)

    by_id_paths: dict[str, Path] = {}
    for index, (tty_name, by_id_name, gpiochip_name) in enumerate(sticks, start=1):
        usb_if = sysfs / "devices" / "usb1" / f"1-{index}" / f"1-{index}:1.0"
        tty_dev = usb_if / tty_name
        tty_dev.mkdir(parents=True)
        (usb_if / gpiochip_name).mkdir()
        # Also create legacy sysfs gpio/gpiochipNNN to ensure we pick the chardev gpiochipN.
        (usb_if / "gpio" / f"gpiochip{800 + index}").mkdir(parents=True)

        class_tty = sysfs / "class" / "tty" / tty_name
        class_tty.mkdir(parents=True)
        (class_tty / "device").symlink_to(tty_dev)

        tty_node = dev / tty_name
        tty_node.touch()
        (dev / gpiochip_name).touch()

        by_id = by_id_dir / by_id_name
        by_id.symlink_to(tty_node)
        by_id_paths[tty_name] = by_id

    return sysfs, dev, by_id_paths


@pytest.mark.skipif(sys.platform == "win32", reason="Linux sysfs tty/gpiochip symlink tests require POSIX")
async def test_cp210x_gpio_reset_isolates_target_stick_among_multiple(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sysfs, dev, by_id = _build_fake_cp210x_sysfs(
        tmp_path,
        [
            ("ttyUSB0", "usb-SMLIGHT_SLZB-07Mg24_AAA-if00-port0", "gpiochip3"),
            ("ttyUSB1", "usb-SMLIGHT_SLZB-07p7_BBB-if00-port0", "gpiochip4"),
        ],
    )
    recorded: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_with_chips(
            recorded,
            {
                str(dev / "gpiochip3"): "cp210x",
                str(dev / "gpiochip4"): "cp210x",
            },
        ),
    )

    # 1. Explicit by-id port isolates gpiochip4 (stick 2), never touching gpiochip3.
    fast_pattern = tuple(GpioPattern(pins=step.pins, delay_s=0.0) for step in SLZB07_GPIO_PATTERN)
    strategy = Cp210xReset(
        port=by_id["ttyUSB1"],
        steps=fast_pattern,
        settle_delay_s=0.0,
        sysfs_root=sysfs,
        dev_root=dev,
    )
    assert isinstance(strategy, ResetStrategy)
    async with MemoryTransport() as tx:
        tx.feed_rx(b"stale")
        await strategy.invoke(tx)
        with pytest.raises(TimeoutError):
            await tx.read(1, timeout=0.01)

    assert recorded["path"] == str(dev / "gpiochip4")
    assert recorded["initial"] == {4: ("OUTPUT", "ACTIVE"), 5: ("OUTPUT", "ACTIVE")}
    assert recorded["updates"] == [
        {4: "INACTIVE", 5: "INACTIVE"},
        {4: "ACTIVE", 5: "INACTIVE"},
        {4: "ACTIVE", 5: "ACTIVE"},
    ]
    assert recorded["reconfigured"] == {4: "INPUT", 5: "INPUT"}
    assert recorded["closed"] is True

    # 2. Auto-detects serial port from transport.url (even wrapped in WireTapTransport).
    recorded2: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_with_chips(
            recorded2,
            {
                str(dev / "gpiochip3"): "cp210x",
                str(dev / "gpiochip4"): "cp210x",
            },
        ),
    )

    class _UrlMemoryTransport(MemoryTransport):
        def __init__(self, url: str) -> None:
            super().__init__()
            self.url = url

    auto_strategy = Cp210xReset(
        steps=fast_pattern,
        settle_delay_s=0.0,
        sysfs_root=sysfs,
        dev_root=dev,
    )
    async with WireTapTransport(_UrlMemoryTransport(str(by_id["ttyUSB0"]))) as tapped:
        await auto_strategy.invoke(tapped)

    assert recorded2["path"] == str(dev / "gpiochip3")
    assert recorded2["reconfigured"] == {4: "INPUT", 5: "INPUT"}

    # 3. Ambiguous multi-stick lookup with no port or chip fails fast instead of guessing.
    with pytest.raises(BootloaderEntryError, match="Multiple 'cp210x' gpiochip devices found"):
        async with MemoryTransport() as tx:
            await auto_strategy.invoke(tx)


@pytest.mark.skipif(sys.platform == "win32", reason="Linux sysfs tty/gpiochip symlink tests require POSIX")
async def test_cp210x_gpio_reset_label_fallback_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sysfs, dev, by_id = _build_fake_cp210x_sysfs(
        tmp_path,
        [("ttyUSB0", "usb-SMLIGHT_SLZB-07Mg24_AAA-if00-port0", "gpiochip3")],
    )
    # Also create a non-cp210x platform gpiochip0.
    (dev / "gpiochip0").touch()
    recorded: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_with_chips(
            recorded,
            {
                str(dev / "gpiochip0"): "platform-gpio",
                str(dev / "gpiochip3"): "cp210x",
            },
        ),
    )

    # Unique label lookup succeeds when exactly one cp210x chip exists.
    assert find_gpiochip_by_label("cp210x", dev_root=dev) == str(dev / "gpiochip3")
    assert find_gpiochip_for_serial_port(by_id["ttyUSB0"], sysfs_root=sysfs, dev_root=dev) == str(dev / "gpiochip3")

    fast_pattern = tuple(GpioPattern(pins=step.pins, delay_s=0.0) for step in SLZB07_GPIO_PATTERN)
    strategy = Cp210xReset(
        steps=fast_pattern,
        settle_delay_s=0.0,
        sysfs_root=sysfs,
        dev_root=dev,
    )
    async with MemoryTransport() as tx:
        await strategy.invoke(tx)
    assert recorded["path"] == str(dev / "gpiochip3")

    # Explicit chip override bypasses sysfs/label lookup.
    recorded_explicit: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_with_chips(recorded_explicit, {str(dev / "gpiochip3"): "cp210x"}),
    )
    explicit = Cp210xReset(
        chip=str(dev / "gpiochip3"),
        steps=fast_pattern,
        settle_delay_s=0.0,
    )
    async with MemoryTransport() as tx:
        await explicit.invoke(tx)
    assert recorded_explicit["path"] == str(dev / "gpiochip3")

    # Label mismatch on the port's gpiochip fails fast.
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_with_chips({}, {str(dev / "gpiochip3"): "ftdi"}),
    )
    mismatch = Cp210xReset(
        port=by_id["ttyUSB0"],
        steps=fast_pattern,
        settle_delay_s=0.0,
        sysfs_root=sysfs,
        dev_root=dev,
    )
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="expected 'cp210x'"):
            await mismatch.invoke(tx)

    # No matching cp210x chip -> BootloaderEntryError.
    with pytest.raises(BootloaderEntryError, match="No 'cp210x' gpiochip device found"):
        find_gpiochip_by_label("cp210x", dev_root=dev)

    # Missing sysfs entry for nonexistent tty -> BootloaderEntryError.
    with pytest.raises(BootloaderEntryError, match="No sysfs tty device found"):
        find_gpiochip_for_serial_port("/dev/ttyUSB99", sysfs_root=sysfs, dev_root=dev)

    # slzb07() factory and constructor validation.
    slzb07 = Cp210xReset.slzb07(port="/dev/ttyUSB0")
    assert slzb07.steps == SLZB07_GPIO_PATTERN
    assert slzb07.port == "/dev/ttyUSB0"
    with pytest.raises(ValueError, match="non-empty"):
        Cp210xReset(chip="")
    with pytest.raises(ValueError, match="non-empty"):
        Cp210xReset(port="")
    with pytest.raises(ValueError, match="non-empty"):
        Cp210xReset(chip_label="")
    with pytest.raises(ValueError, match="non-empty"):
        find_gpiochip_by_label("")
    with pytest.raises(BootloaderEntryError, match="non-empty"):
        find_gpiochip_for_serial_port("")


def _make_fake_gpiod_with_named_lines(
    recorded: dict[str, Any],
    chip_lines: Mapping[str, Mapping[str, int]],
) -> types.ModuleType:
    line_ns = types.SimpleNamespace(
        Direction=types.SimpleNamespace(OUTPUT="OUTPUT", INPUT="INPUT"),
        Value=lambda v: "ACTIVE" if v else "INACTIVE",
    )

    class _LineSettings:
        def __init__(self, *, direction: str, output_value: str | None = None) -> None:
            self.direction = direction
            self.output_value = output_value

    class _Chip:
        def __init__(self, path: str) -> None:
            self._path = path

        def __enter__(self) -> _Chip:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def line_offset_from_id(self, name: str) -> int:
            lines = chip_lines.get(self._path, {})
            if name not in lines:
                raise ValueError(f"Line {name!r} not found on {self._path}")
            return lines[name]

    class _Request:
        def __enter__(self) -> _Request:
            return self

        def __exit__(self, *_exc: object) -> None:
            recorded["closed"] = True

        def set_values(self, values: Mapping[int, str]) -> None:
            recorded.setdefault("updates", []).append(dict(values))

        def reconfigure_lines(self, config: Mapping[int, _LineSettings]) -> None:
            recorded["reconfigured"] = {pin: cfg.direction for pin, cfg in config.items()}

    def _request_lines(*, path: str, consumer: str, config: Mapping[int, _LineSettings]) -> _Request:
        recorded["path"] = path
        recorded["consumer"] = consumer
        recorded["initial"] = {pin: (cfg.direction, cfg.output_value) for pin, cfg in config.items()}
        return _Request()

    class _FakeGpiodModule(types.ModuleType):
        line = line_ns
        LineSettings = _LineSettings
        Chip = _Chip
        request_lines = staticmethod(_request_lines)

    return _FakeGpiodModule("gpiod")


@pytest.mark.parametrize(
    ("profile_key", "expected_port", "expected_backend", "expected_chip", "rst", "flsh", "rst_name", "flsh_name"),
    [
        ("smhub-cc", "/dev/ttyS1", "sbl", "gpiochip2", 11, 12, "cc_rst", "cc_flsh"),
        ("smhub-efr", "/dev/ttyS2", "gecko", "gpiochip3", 7, 6, "efr32_rst", "efr32_flsh"),
        ("smhub-user", "/dev/ttyS3", None, "gpiochip3", 1, 0, "addon_rst", "addon_flsh"),
        ("smhub-addon", "/dev/ttyS3", None, "gpiochip3", 1, 0, "addon_rst", "addon_flsh"),
    ],
)
async def test_smhub_board_profiles_and_named_gpiod_reset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    profile_key: str,
    expected_port: str,
    expected_backend: str | None,
    expected_chip: str,
    rst: int,
    flsh: int,
    rst_name: str,
    flsh_name: str,
) -> None:
    profile = SMHUB_PROFILES[profile_key]
    assert profile.port == expected_port
    assert profile.backend == expected_backend
    assert profile.gpio_chip == f"/dev/{expected_chip}"
    assert (profile.reset_line, profile.boot_line) == (rst, flsh)
    assert (profile.reset_line_name, profile.boot_line_name) == (rst_name, flsh_name)

    dev = tmp_path / "dev"
    dev.mkdir()
    for n in range(5):
        (dev / f"gpiochip{n}").touch()

    # Exact SMHUB Linux 6.18 gpioinfo layout.
    chip_lines = {
        str(dev / "gpiochip2"): {"cc_rst": 11, "cc_flsh": 12},
        str(dev / "gpiochip3"): {"addon_flsh": 0, "addon_rst": 1, "efr32_flsh": 6, "efr32_rst": 7},
    }
    recorded: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_with_named_lines(recorded, chip_lines))

    # 1. Default by_name=True resolves dynamically across kernel chip numbering.
    strategy = profile.reset_strategy(by_name=True, step_delay_s=0.0, settle_delay_s=0.0, dev_root=dev)
    assert isinstance(strategy, GpiodReset)
    assert isinstance(strategy, ResetStrategy)
    async with MemoryTransport() as tx:
        await strategy.invoke(tx)

    assert recorded["path"] == str(dev / expected_chip)
    assert recorded["initial"] == {rst: ("OUTPUT", "ACTIVE"), flsh: ("OUTPUT", "ACTIVE")}
    assert recorded["updates"] == [
        {rst: "INACTIVE", flsh: "INACTIVE"},
        {rst: "ACTIVE", flsh: "INACTIVE"},
        {rst: "ACTIVE", flsh: "ACTIVE"},
    ]
    assert recorded["reconfigured"] == {rst: "INPUT", flsh: "INPUT"}
    assert recorded["closed"] is True

    # 2. Direct by_name=False binds directly to gpio_chip + line offsets.
    recorded_direct: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_with_named_lines(recorded_direct, {}))
    direct = profile.reset_strategy(by_name=False, step_delay_s=0.0, settle_delay_s=0.0)
    assert isinstance(direct, GpiodPatternReset)
    async with MemoryTransport() as tx:
        await direct.invoke(tx)
    assert recorded_direct["path"] == f"/dev/{expected_chip}"
    assert recorded_direct["initial"] == {rst: ("OUTPUT", "ACTIVE"), flsh: ("OUTPUT", "ACTIVE")}


async def test_named_gpiod_reset_handles_kernel_chip_shift_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = tmp_path / "dev"
    dev.mkdir()
    for n in range(3):
        (dev / f"gpiochip{n}").touch()

    # Older SMHUB Linux 5.10 chip numbering (cc on gpiochip1, efr/addon on gpiochip2).
    legacy_lines = {
        str(dev / "gpiochip1"): {"cc_rst": 11, "cc_flsh": 12},
        str(dev / "gpiochip2"): {"efr32_flsh": 6, "efr32_rst": 7},
    }
    recorded: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_with_named_lines(recorded, legacy_lines))

    async with MemoryTransport() as tx:
        await SMHUB_CC_PROFILE.reset_strategy(by_name=True, step_delay_s=0.0, settle_delay_s=0.0, dev_root=dev).invoke(
            tx
        )
    assert recorded["path"] == str(dev / "gpiochip1")

    # Missing line names -> BootloaderEntryError.
    with pytest.raises(BootloaderEntryError, match="No gpiochip"):
        find_gpio_lines_by_name(("addon_rst", "addon_flsh"), dev_root=dev)

    # Ambiguous duplicate line names across chips -> BootloaderEntryError.
    dup_lines = {
        str(dev / "gpiochip1"): {"cc_rst": 11, "cc_flsh": 12},
        str(dev / "gpiochip2"): {"cc_rst": 11, "cc_flsh": 12},
    }
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_with_named_lines({}, dup_lines))
    with pytest.raises(BootloaderEntryError, match="Multiple gpiochips"):
        find_gpio_lines_by_name(("cc_rst", "cc_flsh"), dev_root=dev)

    # Validation checks.
    assert SMHUB_EFR_PROFILE.port == "/dev/ttyS2"
    assert SMHUB_USER_PROFILE.port == "/dev/ttyS3"
    with pytest.raises(ValueError, match="distinct"):
        make_active_low_boot_pattern(7, 7)
    with pytest.raises(ValueError, match="At least one"):
        find_gpio_lines_by_name(())
    with pytest.raises(ValueError, match="non-empty"):
        find_gpio_lines_by_name(("",))
    with pytest.raises(ValueError, match="distinct"):
        GpiodReset("cc_rst", "cc_rst")
    with pytest.raises(ValueError, match="distinct"):
        BoardProfile("bad", "/dev/ttyS1", None, "/dev/gpiochip2", 11, 11, "a", "b")


async def test_esp_usb_jtag_reset_strategy_sequence_and_app_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[Any, ...]] = []

    async def _fake_sleep(delay: float) -> None:
        events.append(("sleep", delay))

    monkeypatch.setattr(asyncio, "sleep", _fake_sleep)

    strategy = EspUsbJtagReset(
        idle_delay_s=0.1,
        strap_delay_s=0.08,
        reset_delay_s=0.05,
        settle_delay_s=0.02,
    )
    assert isinstance(strategy, ResetStrategy)
    assert strategy.name == "esp_usb_jtag"

    async with _RecordingSerialTransport(events) as tx:
        await strategy.invoke(tx)
        assert events == [
            ("set_lines", None, False),
            ("set_lines", False, None),
            ("sleep", 0.1),
            ("set_lines", True, None),
            ("set_lines", None, False),
            ("sleep", 0.08),
            ("set_lines", None, True),
            ("set_lines", False, None),
            ("set_lines", None, True),
            ("sleep", 0.05),
            ("set_lines", False, None),
            ("set_lines", None, False),
            ("sleep", 0.02),
            ("clear_rx",),
        ]

    # reset_to_app tolerates BrokenPipeError on RTS release (USB peripheral reset).
    events.clear()

    class _EpipeOnReleaseTransport(_RecordingSerialTransport):
        async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
            await super().set_lines(dtr=dtr, rts=rts)
            if rts is False:
                raise BrokenPipeError("USB peripheral reset")

    tx_app = _EpipeOnReleaseTransport(events)
    await tx_app.open()
    try:
        await strategy.reset_to_app(tx_app)
    finally:
        await tx_app.close(clear_lines=False)

    assert events == [
        ("set_lines", False, True),
        ("sleep", 0.05),
        ("set_lines", False, False),
        ("sleep", 0.02),
    ]

    # Rejects non-SerialControl transports cleanly.
    tcp = TcpTransport("127.0.0.1", 6638)
    with pytest.raises(BootloaderEntryError, match="SerialControl"):
        await strategy.invoke(tcp)
    with pytest.raises(BootloaderEntryError, match="SerialControl"):
        await strategy.reset_to_app(tcp)


async def test_esp_usb_jtag_enter_bootloader_failure_and_cancel_cleanup_order() -> None:
    # Failing on call 1 must deassert RTS before DTR in finally cleanup.
    events: list[tuple[Any, ...]] = []
    async with _RecordingSerialTransport(
        events,
        fail_on_call=1,
        fail_exc=TransportError("initial line write failed"),
    ) as tx:
        strategy = EspUsbJtagReset(idle_delay_s=0.0, strap_delay_s=0.0, reset_delay_s=0.0, settle_delay_s=0.0)
        with pytest.raises(BootloaderEntryError, match="ESP USB-Serial/JTAG bootloader reset failed"):
            await strategy.enter_bootloader(tx)
        assert events == [
            ("set_lines", None, False),
            ("set_lines", None, False),
            ("set_lines", False, None),
        ]

    # CancelledError during strap_delay_s must also deassert RTS before DTR.
    cancel_events: list[tuple[Any, ...]] = []
    async with _RecordingSerialTransport(cancel_events) as tx:
        strategy = EspUsbJtagReset(idle_delay_s=0.0, strap_delay_s=10.0, reset_delay_s=0.0, settle_delay_s=0.0)
        task = asyncio.create_task(strategy.enter_bootloader(tx))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancel_events[-2:] == [
            ("set_lines", None, False),
            ("set_lines", False, None),
        ]


async def test_esp_usb_jtag_reset_to_app_errno_scoping(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)
    strategy = EspUsbJtagReset(reset_delay_s=0.05, settle_delay_s=0.02)

    # 1. Tolerates TransportError wrapping OSError(EPIPE) and OSError(ENODEV) on RTS release.
    for err_no, msg in ((errno.EPIPE, "Broken pipe"), (errno.ENODEV, "No such device")):
        events: list[tuple[Any, ...]] = []
        wrapped = TransportError(f"USB disconnect ({msg})")
        wrapped.__cause__ = OSError(err_no, msg)
        tx = _RecordingSerialTransport(events, fail_on_call=2, fail_exc=wrapped)
        await tx.open()
        try:
            await strategy.reset_to_app(tx)
        finally:
            await tx.close(clear_lines=False)
        assert events == [
            ("set_lines", False, True),
            ("set_lines", False, False),
        ]

    # 2. Propagates TransportError wrapping OSError(EACCES) on RTS release as BootloaderEntryError.
    events = []
    eacces_wrapped = TransportError("Permission denied")
    eacces_wrapped.__cause__ = OSError(errno.EACCES, "Permission denied")
    tx_eacces = _RecordingSerialTransport(events, fail_on_call=2, fail_exc=eacces_wrapped)
    await tx_eacces.open()
    try:
        with pytest.raises(BootloaderEntryError, match="ESP USB-Serial/JTAG app reset failed"):
            await strategy.reset_to_app(tx_eacces)
    finally:
        await tx_eacces.close(clear_lines=False)

    # 3. Propagates non-disconnect OSError (EBADF) and bare TransportError on RTS release.
    for exc in (OSError(errno.EBADF, "Bad file descriptor"), TransportError("unexpected transport failure")):
        tx_err = _RecordingSerialTransport([], fail_on_call=2, fail_exc=exc)
        await tx_err.open()
        try:
            with pytest.raises(BootloaderEntryError, match="ESP USB-Serial/JTAG app reset failed"):
                await strategy.reset_to_app(tx_err)
        finally:
            await tx_err.close(clear_lines=False)

    # 4. Initial set_lines(dtr=False, rts=True) TransportError raises BootloaderEntryError.
    tx_init = _RecordingSerialTransport([], fail_on_call=1, fail_exc=TransportError("initial assert failed"))
    await tx_init.open()
    try:
        with pytest.raises(BootloaderEntryError, match="ESP USB-Serial/JTAG app reset failed"):
            await strategy.reset_to_app(tx_init)
    finally:
        await tx_init.close(clear_lines=False)


async def test_gpiod_release_to_input_on_error_and_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    fast_pattern = tuple(GpioPattern(pins=step.pins, delay_s=0.0) for step in SLZB07_GPIO_PATTERN)

    # (a) set_values raises OSError(EIO) on 2nd call -> BootloaderEntryError, lines reconfigured to INPUT & closed.
    err_recorded: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_with_chips(
            err_recorded,
            {"/dev/gpiochip4": "cp210x"},
            fail_set_values_on_call=2,
            fail_set_values_exc=OSError(errno.EIO, "i/o error"),
        ),
    )
    strategy = Cp210xReset(chip="/dev/gpiochip4", steps=fast_pattern, settle_delay_s=0.0)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="i/o error"):
            await strategy.invoke(tx)
    assert err_recorded["reconfigured"] == {4: "INPUT", 5: "INPUT"}
    assert err_recorded["closed"] is True

    # (b) CancelledError during a step delay -> CancelledError, lines reconfigured to INPUT & closed.
    cancel_recorded: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_with_chips(cancel_recorded, {"/dev/gpiochip4": "cp210x"}),
    )
    slow_steps = (
        GpioPattern(pins={4: True, 5: True}, delay_s=0.0),
        GpioPattern(pins={4: False, 5: False}, delay_s=10.0),
        GpioPattern(pins={4: True, 5: False}, delay_s=0.0),
    )
    cancel_strategy = Cp210xReset(chip="/dev/gpiochip4", steps=slow_steps, settle_delay_s=0.0)
    async with MemoryTransport() as tx:
        task = asyncio.create_task(cancel_strategy.invoke(tx))
        async with asyncio.timeout(1.0):
            while "updates" not in cancel_recorded:
                await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancel_recorded["reconfigured"] == {4: "INPUT", 5: "INPUT"}
    assert cancel_recorded["closed"] is True


def _make_fake_gpiod_multi_chip(
    recorded: dict[str, Any],
    chip_lines: Mapping[str, Mapping[str, int]],
    *,
    fail_open_paths: set[str] | None = None,
    fail_set_values_on: tuple[str, int] | None = None,
    fail_set_values_exc: Exception | None = None,
) -> types.ModuleType:
    line_ns = types.SimpleNamespace(
        Direction=types.SimpleNamespace(OUTPUT="OUTPUT", INPUT="INPUT"),
        Value=lambda v: "ACTIVE" if v else "INACTIVE",
    )
    chips_rec: dict[str, dict[str, Any]] = recorded.setdefault("chips", {})
    events: list[tuple[Any, ...]] = recorded.setdefault("events", [])

    class _LineSettings:
        def __init__(self, *, direction: str, output_value: str | None = None) -> None:
            self.direction = direction
            self.output_value = output_value

    class _Chip:
        def __init__(self, path: str) -> None:
            self._path = path

        def __enter__(self) -> _Chip:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def line_offset_from_id(self, name: str) -> int:
            lines = chip_lines.get(self._path, {})
            if name not in lines:
                raise ValueError(f"Line {name!r} not found on {self._path}")
            return lines[name]

    class _Request:
        def __init__(self, path: str) -> None:
            self._path = path
            self._set_calls = 0

        def __enter__(self) -> _Request:
            return self

        def __exit__(self, *_exc: object) -> None:
            chips_rec[self._path]["closed"] = True
            events.append(("close", self._path))

        def set_values(self, values: Mapping[int, str]) -> None:
            self._set_calls += 1
            if fail_set_values_on is not None and (self._path, self._set_calls) == fail_set_values_on:
                raise (fail_set_values_exc if fail_set_values_exc is not None else OSError(errno.EIO, "i/o error"))
            val_dict = dict(values)
            chips_rec[self._path].setdefault("updates", []).append(val_dict)
            events.append(("set_values", self._path, val_dict))

        def reconfigure_lines(self, config: Mapping[int, _LineSettings]) -> None:
            dirs = {pin: cfg.direction for pin, cfg in config.items()}
            chips_rec[self._path]["reconfigured"] = dirs
            events.append(("reconfigure", self._path, dirs))

    def _request_lines(*, path: str, consumer: str, config: Mapping[int, _LineSettings]) -> _Request:
        if fail_open_paths and path in fail_open_paths:
            raise OSError(errno.EBUSY, f"Device or resource busy: {path}")
        initial = {pin: (cfg.direction, cfg.output_value) for pin, cfg in config.items()}
        chips_rec[path] = {"consumer": consumer, "initial": initial, "updates": [], "closed": False}
        events.append(("open", path, initial))
        return _Request(path)

    class _FakeGpiodModule(types.ModuleType):
        line = line_ns
        LineSettings = _LineSettings
        Chip = _Chip
        request_lines = staticmethod(_request_lines)

    return _FakeGpiodModule("gpiod")


async def test_gpiod_multi_chip_reset_named_explicit_and_same_chip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = tmp_path / "dev"
    dev.mkdir()
    for n in range(4):
        (dev / f"gpiochip{n}").touch()

    chip1 = str(dev / "gpiochip1")
    chip3 = str(dev / "gpiochip3")
    chip_lines = {
        chip1: {"efr32_rst": 7},
        chip3: {"efr32_flsh": 2},
    }

    # 1. Named DTS lines across two separate gpiochips.
    recorded: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_multi_chip(recorded, chip_lines))

    assert find_gpio_line_by_name("efr32_rst", dev_root=dev) == (chip1, 7)
    assert find_gpio_line_by_name("efr32_flsh", dev_root=dev) == (chip3, 2)

    strategy = GpiodMultiChipReset(
        "efr32_rst",
        "efr32_flsh",
        step_delay_s=0.0,
        consumer="test-multi",
        settle_delay_s=0.0,
        dev_root=dev,
    )
    assert isinstance(strategy, ResetStrategy)
    assert strategy.name == "gpiod_multi"

    async with MemoryTransport() as tx:
        tx.feed_rx(b"stale-uart")
        await strategy.invoke(tx)
        with pytest.raises(TimeoutError):
            await tx.read(1, timeout=0.01)

    assert recorded["chips"][chip1]["consumer"] == "test-multi"
    assert recorded["chips"][chip3]["consumer"] == "test-multi"
    assert recorded["chips"][chip1]["initial"] == {7: ("OUTPUT", "ACTIVE")}
    assert recorded["chips"][chip3]["initial"] == {2: ("OUTPUT", "ACTIVE")}
    assert recorded["events"] == [
        ("open", chip1, {7: ("OUTPUT", "ACTIVE")}),
        ("open", chip3, {2: ("OUTPUT", "ACTIVE")}),
        ("set_values", chip1, {7: "INACTIVE"}),
        ("set_values", chip3, {2: "INACTIVE"}),
        ("set_values", chip1, {7: "ACTIVE"}),
        ("set_values", chip3, {2: "INACTIVE"}),
        ("set_values", chip1, {7: "ACTIVE"}),
        ("set_values", chip3, {2: "ACTIVE"}),
        ("reconfigure", chip3, {2: "INPUT"}),
        ("close", chip3),
        ("reconfigure", chip1, {7: "INPUT"}),
        ("close", chip1),
    ]
    assert recorded["chips"][chip1]["reconfigured"] == {7: "INPUT"}
    assert recorded["chips"][chip1]["closed"] is True
    assert recorded["chips"][chip3]["reconfigured"] == {2: "INPUT"}
    assert recorded["chips"][chip3]["closed"] is True

    # 2. Explicit (chip, line) pairs across two chips.
    explicit_rec: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_multi_chip(explicit_rec, {}))
    explicit = GpiodMultiChipReset(
        ("gpiochip1", 7),
        ("/dev/gpiochip3", 2),
        step_delay_s=0.0,
        settle_delay_s=0.0,
    )
    async with MemoryTransport() as tx:
        await explicit.invoke(tx)

    assert list(explicit_rec["chips"].keys()) == ["/dev/gpiochip1", "/dev/gpiochip3"]
    assert explicit_rec["chips"]["/dev/gpiochip1"]["initial"] == {7: ("OUTPUT", "ACTIVE")}
    assert explicit_rec["chips"]["/dev/gpiochip3"]["initial"] == {2: ("OUTPUT", "ACTIVE")}
    assert explicit_rec["chips"]["/dev/gpiochip1"]["updates"] == [
        {7: "INACTIVE"},
        {7: "ACTIVE"},
        {7: "ACTIVE"},
    ]
    assert explicit_rec["chips"]["/dev/gpiochip3"]["updates"] == [
        {2: "INACTIVE"},
        {2: "INACTIVE"},
        {2: "ACTIVE"},
    ]
    assert explicit_rec["chips"]["/dev/gpiochip1"]["reconfigured"] == {7: "INPUT"}
    assert explicit_rec["chips"]["/dev/gpiochip1"]["closed"] is True
    assert explicit_rec["chips"]["/dev/gpiochip3"]["reconfigured"] == {2: "INPUT"}
    assert explicit_rec["chips"]["/dev/gpiochip3"]["closed"] is True

    # 3. Same-chip resolution opens a single request for both lines.
    same_chip_lines = {chip1: {"efr32_rst": 7, "efr32_flsh": 2}}
    same_rec: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_multi_chip(same_rec, same_chip_lines))
    same_strategy = GpiodMultiChipReset(
        "efr32_rst",
        "efr32_flsh",
        step_delay_s=0.0,
        settle_delay_s=0.0,
        dev_root=dev,
    )
    async with MemoryTransport() as tx:
        await same_strategy.invoke(tx)

    assert list(same_rec["chips"].keys()) == [chip1]
    assert same_rec["chips"][chip1]["initial"] == {7: ("OUTPUT", "ACTIVE"), 2: ("OUTPUT", "ACTIVE")}
    assert same_rec["chips"][chip1]["updates"] == [
        {7: "INACTIVE", 2: "INACTIVE"},
        {7: "ACTIVE", 2: "INACTIVE"},
        {7: "ACTIVE", 2: "ACTIVE"},
    ]
    assert same_rec["chips"][chip1]["reconfigured"] == {7: "INPUT", 2: "INPUT"}
    assert same_rec["chips"][chip1]["closed"] is True


async def test_gpiod_multi_chip_reset_error_and_cancellation_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = tmp_path / "dev"
    dev.mkdir()
    for n in range(4):
        (dev / f"gpiochip{n}").touch()

    chip1 = str(dev / "gpiochip1")
    chip3 = str(dev / "gpiochip3")
    chip_lines = {
        chip1: {"efr32_rst": 7},
        chip3: {"efr32_flsh": 2},
    }

    # (a) OSError(EIO) mid-pattern on chip3 -> BootloaderEntryError, BOTH chips reconfigured to INPUT & closed.
    err_rec: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_multi_chip(
            err_rec,
            chip_lines,
            fail_set_values_on=(chip3, 2),
            fail_set_values_exc=OSError(errno.EIO, "i/o error"),
        ),
    )
    strategy = GpiodMultiChipReset("efr32_rst", "efr32_flsh", step_delay_s=0.0, settle_delay_s=0.0, dev_root=dev)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="i/o error"):
            await strategy.invoke(tx)
    assert err_rec["chips"][chip1]["reconfigured"] == {7: "INPUT"}
    assert err_rec["chips"][chip1]["closed"] is True
    assert err_rec["chips"][chip3]["reconfigured"] == {2: "INPUT"}
    assert err_rec["chips"][chip3]["closed"] is True

    # (b) Opening chip3 fails -> BootloaderEntryError, chip1 is still reconfigured to INPUT & closed.
    open_err_rec: dict[str, Any] = {}
    monkeypatch.setitem(
        sys.modules,
        "gpiod",
        _make_fake_gpiod_multi_chip(open_err_rec, chip_lines, fail_open_paths={chip3}),
    )
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="Device or resource busy"):
            await strategy.invoke(tx)
    assert list(open_err_rec["chips"].keys()) == [chip1]
    assert open_err_rec["chips"][chip1]["reconfigured"] == {7: "INPUT"}
    assert open_err_rec["chips"][chip1]["closed"] is True

    # (c) CancelledError during a step delay -> propagates CancelledError, BOTH chips reconfigured to INPUT & closed.
    cancel_rec: dict[str, Any] = {}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_multi_chip(cancel_rec, chip_lines))
    slow_strategy = GpiodMultiChipReset("efr32_rst", "efr32_flsh", step_delay_s=10.0, settle_delay_s=0.0, dev_root=dev)
    async with MemoryTransport() as tx:
        task = asyncio.create_task(slow_strategy.invoke(tx))
        async with asyncio.timeout(1.0):
            while len(cancel_rec.get("chips", {})) < 2:
                await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert cancel_rec["chips"][chip1]["reconfigured"] == {7: "INPUT"}
    assert cancel_rec["chips"][chip1]["closed"] is True
    assert cancel_rec["chips"][chip3]["reconfigured"] == {2: "INPUT"}
    assert cancel_rec["chips"][chip3]["closed"] is True


async def test_gpiod_multi_chip_reset_resolution_and_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = tmp_path / "dev"
    dev.mkdir()
    for n in range(3):
        (dev / f"gpiochip{n}").touch()

    chip1 = str(dev / "gpiochip1")
    chip2 = str(dev / "gpiochip2")

    # Missing line name -> BootloaderEntryError.
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_multi_chip({}, {chip1: {"efr32_rst": 7}}))
    with pytest.raises(BootloaderEntryError, match="No gpiochip"):
        find_gpio_line_by_name("missing_line", dev_root=dev)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="No gpiochip"):
            await GpiodMultiChipReset(
                "efr32_rst", "missing_line", step_delay_s=0.0, settle_delay_s=0.0, dev_root=dev
            ).invoke(tx)

    # Ambiguous line name present on multiple chips -> BootloaderEntryError.
    dup_lines = {chip1: {"dup_rst": 7}, chip2: {"dup_rst": 3}}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_multi_chip({}, dup_lines))
    with pytest.raises(BootloaderEntryError, match="Multiple gpiochips"):
        find_gpio_line_by_name("dup_rst", dev_root=dev)

    # Distinct specs resolving to the same (chip, offset) -> BootloaderEntryError.
    same_offset_lines = {chip1: {"efr32_rst": 7}}
    monkeypatch.setitem(sys.modules, "gpiod", _make_fake_gpiod_multi_chip({}, same_offset_lines))
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="same GPIO line"):
            await GpiodMultiChipReset(
                "efr32_rst", (chip1, 7), step_delay_s=0.0, settle_delay_s=0.0, dev_root=dev
            ).invoke(tx)

    # Validation checks -> ValueError.
    with pytest.raises(ValueError, match="non-empty"):
        find_gpio_line_by_name("")
    with pytest.raises(ValueError, match="non-empty"):
        GpiodMultiChipReset("", "efr32_flsh")
    with pytest.raises(ValueError, match="non-empty"):
        GpiodMultiChipReset("efr32_rst", "")
    with pytest.raises(ValueError, match="distinct"):
        GpiodMultiChipReset("efr32_rst", "efr32_rst")
    with pytest.raises(ValueError, match="distinct"):
        GpiodMultiChipReset(("gpiochip1", 7), ("/dev/gpiochip1", 7))
    with pytest.raises(ValueError, match="non-empty"):
        GpiodMultiChipReset(("", 7), ("gpiochip3", 2))
    with pytest.raises(ValueError, match="reset_line line"):
        GpiodMultiChipReset(("gpiochip1", -1), ("gpiochip3", 2))
    with pytest.raises(ValueError, match="boot_line line"):
        GpiodMultiChipReset(("gpiochip1", 7), ("gpiochip3", True))
    with pytest.raises(ValueError, match="step_delay_s"):
        GpiodMultiChipReset("efr32_rst", "efr32_flsh", step_delay_s=-0.1)
    with pytest.raises(ValueError, match="settle_delay_s"):
        GpiodMultiChipReset("efr32_rst", "efr32_flsh", settle_delay_s=-0.1)


class _ConnectFailOnceBackend:
    name: str = "dummy"

    def __init__(self, *, fail_connects: int = 1) -> None:
        self._remaining_fails = fail_connects
        self.connect_attempts = 0
        self.reset_called = False

    async def connect(self, transport: ByteTransport) -> None:
        del transport
        self.connect_attempts += 1
        if self._remaining_fails > 0:
            self._remaining_fails -= 1
            raise BootloaderEntryError(f"connect attempt {self.connect_attempts} failed")

    async def identify(self, transport: ByteTransport) -> TargetInfo:
        del transport
        return TargetInfo(backend=self.name, chip_name="TEST", flash_size=1024)

    def validate(self, target: TargetInfo, image: FirmwareImage, *, force: bool = False) -> None:
        del target, image, force

    async def erase(
        self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage, *, mode: str = "full"
    ) -> None:
        del transport, target, image, mode

    async def write(
        self,
        transport: ByteTransport,
        target: TargetInfo,
        image: FirmwareImage,
        *,
        on_progress: Any = None,
    ) -> None:
        del transport, target, image
        if on_progress is not None:
            on_progress(4, 4)

    async def verify(self, transport: ByteTransport, target: TargetInfo, image: FirmwareImage) -> None:
        del transport, target, image

    async def reset(self, transport: ByteTransport, target: TargetInfo) -> None:
        del transport, target
        self.reset_called = True


class _FakeAppProbe:
    name: str = "fake_app"
    default_baudrates: tuple[int, ...] = (115200,)

    def __init__(self) -> None:
        self.entered = False

    async def probe(self, transport: ByteTransport) -> AppInfo | None:
        del transport
        return AppInfo(protocol="fake_app", version="1.0", bootloader_backend="dummy")

    async def enter_bootloader(self, transport: ByteTransport) -> int | None:
        del transport
        self.entered = True
        return None


async def test_fallback_reset_and_session_multi_strategy_hardware_only() -> None:
    invoked: list[str] = []

    async def _first(_tx: ByteTransport) -> None:
        invoked.append("generic")

    async def _second(_tx: ByteTransport) -> None:
        invoked.append("generic2")

    s1 = CallbackReset(_first, name="generic")
    s2 = CallbackReset(_second, name="generic2")
    backend = _ConnectFailOnceBackend(fail_connects=1)
    backends = BackendRegistry()
    backends.register(backend)
    img = FirmwareImage.from_bytes(b"\x01\x02\x03\x04", format=FirmwareFormat.RAW_BIN)

    async with MemoryTransport() as tx:
        session = FlashSession(tx, reset=[s1, s2], backends=backends)
        assert isinstance(session.reset, FallbackReset)
        result = await session.flash(img, backend="dummy", entry_mode="hardware_only")

    assert invoked == ["generic", "generic2"]
    assert backend.connect_attempts == 2
    assert result.target.chip_name == "TEST"


async def test_session_multi_strategy_auto_falls_back_to_app_probe() -> None:
    invoked: list[str] = []

    async def _first(_tx: ByteTransport) -> None:
        invoked.append("s1")
        raise BootloaderEntryError("s1 invoke failed")

    async def _second(_tx: ByteTransport) -> None:
        invoked.append("s2")

    s1 = CallbackReset(_first, name="s1")
    s2 = CallbackReset(_second, name="s2")
    backend = _ConnectFailOnceBackend(fail_connects=1)
    backends = BackendRegistry()
    backends.register(backend)
    probe = _FakeAppProbe()
    probes = ProbeRegistry()
    probes.register(probe)
    img = FirmwareImage.from_bytes(b"\x01\x02\x03\x04", format=FirmwareFormat.RAW_BIN)

    async with MemoryTransport() as tx:
        session = FlashSession(tx, reset=[s1, s2], backends=backends, probes=probes)
        result = await session.flash(img, backend="dummy", entry_mode="auto")

    assert invoked == ["s1", "s2"]
    assert probe.entered is True
    assert result.probe is not None
    assert result.probe.app.protocol == "fake_app"


async def test_fallback_reset_validation_and_invoke() -> None:
    with pytest.raises(ValueError, match="at least one"):
        FallbackReset([])
    async with MemoryTransport() as tx:
        with pytest.raises(ValueError, match="must not be empty"):
            FlashSession(tx, reset=[])

    called: list[str] = []

    async def _fail(_tx: ByteTransport) -> None:
        called.append("fail")
        raise BootloaderEntryError("nope")

    async def _ok(_tx: ByteTransport) -> None:
        called.append("ok")

    fb = FallbackReset([CallbackReset(_fail, name="a"), CallbackReset(_ok, name="b")])
    async with MemoryTransport() as tx:
        await fb.invoke(tx)
    assert called == ["fail", "ok"]


def test_esp_reset_for_port_and_auto_reset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert ESP_USB_JTAG_VID_PID == (0x303A, 0x1001)
    real_dev = tmp_path / "ttyACM0"
    real_dev.write_text("")
    symlink_dev = tmp_path / "by-id-esp"
    symlink_dev.symlink_to(real_dev)

    fake_ports: Sequence[Any] = [
        types.SimpleNamespace(device=str(real_dev), vid=0x303A, pid=0x1001),
        types.SimpleNamespace(device="/dev/ttyUSB0", vid=0x10C4, pid=0xEA60),
    ]
    fake_list_ports = types.SimpleNamespace(comports=lambda: list(fake_ports))
    fake_tools = types.SimpleNamespace(list_ports=fake_list_ports)
    monkeypatch.setitem(sys.modules, "serial.tools", fake_tools)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", fake_list_ports)

    assert isinstance(esp_reset_for_port(str(real_dev)), EspUsbJtagReset)
    assert isinstance(esp_reset_for_port(symlink_dev), EspUsbJtagReset)
    assert isinstance(esp_reset_for_port("/dev/ttyUSB0"), EspClassicReset)
    assert isinstance(esp_reset_for_port("/dev/ttyUnknown"), EspClassicReset)

    auto = EspAutoReset()
    serial_jtag = SerialTransport(str(real_dev))
    assert isinstance(auto.resolve(serial_jtag), EspUsbJtagReset)
    wrapped = WireTapTransport(serial_jtag)
    assert isinstance(auto.resolve(wrapped), EspUsbJtagReset)
    serial_classic = SerialTransport("/dev/ttyUSB0")
    assert isinstance(auto.resolve(serial_classic), EspClassicReset)


async def test_esp_auto_reset_invokes_selected_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    invoked: list[str] = []

    class _MockJtag(EspUsbJtagReset):
        async def invoke(self, transport: ByteTransport) -> None:
            del transport
            invoked.append("jtag")

    class _MockClassic(EspClassicReset):
        async def invoke(self, transport: ByteTransport) -> None:
            del transport
            invoked.append("classic")

    fake_ports = [types.SimpleNamespace(device="/dev/ttyACM0", vid=0x303A, pid=0x1001)]
    fake_list_ports = types.SimpleNamespace(comports=lambda: list(fake_ports))
    monkeypatch.setitem(sys.modules, "serial.tools", types.SimpleNamespace(list_ports=fake_list_ports))
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", fake_list_ports)

    async with MemoryTransport() as tx:
        await EspAutoReset("/dev/ttyACM0", usb_jtag=_MockJtag(), classic=_MockClassic()).invoke(tx)
        await EspAutoReset("/dev/ttyUSB0", usb_jtag=_MockJtag(), classic=_MockClassic()).invoke(tx)

    assert invoked == ["jtag", "classic"]


def test_gpiochip_enumeration_propagates_eacces_instead_of_selecting_chip1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    from flashio.reset.gpio import find_gpio_lines_by_name

    (tmp_path / "gpiochip0").touch()
    (tmp_path / "gpiochip1").touch()

    class _Chip:
        def __init__(self, path: str) -> None:
            if Path(path).name == "gpiochip0":
                raise PermissionError(errno.EACCES, "Permission denied", path)
            self._lines = {"cc_rst": 7, "cc_flsh": 8}

        def __enter__(self) -> _Chip:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def get_info(self) -> Any:
            return types.SimpleNamespace(label="cp210x")

        def line_offset_from_id(self, name: str) -> int:
            if name not in self._lines:
                raise FileNotFoundError(errno.ENOENT, "No such line")
            return self._lines[name]

    fake_gpiod = types.SimpleNamespace(Chip=_Chip, request_lines=lambda **_kw: None)
    monkeypatch.setitem(sys.modules, "gpiod", fake_gpiod)

    with pytest.raises(BootloaderEntryError, match=r"Permission denied.*gpiochip0") as exc_info:
        find_gpio_lines_by_name(("cc_rst", "cc_flsh"), dev_root=tmp_path)
    assert isinstance(exc_info.value.__cause__, PermissionError)

    with pytest.raises(BootloaderEntryError, match=r"Permission denied.*gpiochip0") as label_exc:
        find_gpiochip_by_label("cp210x", dev_root=tmp_path)
    assert isinstance(label_exc.value.__cause__, PermissionError)


async def test_esp_auto_reset_to_app_releases_rts_on_cancellation() -> None:
    strategy = EspAutoReset(classic=EspClassicReset(reset_delay_s=5.0, settle_delay_s=0.0))
    async with MemoryTransport() as tx:
        task = asyncio.create_task(strategy.reset_to_app(tx))
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert tx.rts_history[-1] is False


async def test_esp_auto_reset_and_fallback_additional_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    from flashio.errors import TransportError
    from flashio.reset.dtr_rts import _port_matches

    monkeypatch.setattr(sys, "platform", "win32")
    assert _port_matches("COM12", r"\\.\com12", r"\\.\com12") is True
    assert _port_matches("COM12", "COM13", "COM13") is False
    monkeypatch.setattr(sys, "platform", "linux")

    fake_lp = types.SimpleNamespace(comports=lambda: [types.SimpleNamespace(device=None, vid=0x303A, pid=0x1001)])
    monkeypatch.setitem(sys.modules, "serial.tools", types.SimpleNamespace(list_ports=fake_lp))
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", fake_lp)
    assert isinstance(esp_reset_for_port("/dev/ttyACM0"), EspClassicReset)

    monkeypatch.setitem(sys.modules, "serial.tools", None)
    assert isinstance(esp_reset_for_port("/dev/ttyACM0"), EspClassicReset)

    jtag_called = False

    class _JtagStub(EspUsbJtagReset):
        async def reset_to_app(self, transport: ByteTransport) -> None:
            nonlocal jtag_called
            del transport
            jtag_called = True

    auto_jtag = EspAutoReset(usb_jtag=_JtagStub())
    monkeypatch.setattr(auto_jtag, "resolve", lambda _t=None: _JtagStub())
    async with MemoryTransport() as tx:
        await auto_jtag.reset_to_app(tx)
    assert jtag_called is True

    auto_classic = EspAutoReset(classic=EspClassicReset(reset_delay_s=0.0, settle_delay_s=0.005))
    async with MemoryTransport() as tx:
        await auto_classic.reset_to_app(tx)
        assert tx.rts_history == [True, False]

    with pytest.raises(BootloaderEntryError, match="SerialControl"):
        await auto_classic.reset_to_app(object())  # type: ignore[arg-type]

    class _ErrLinesTransport(MemoryTransport):
        async def set_lines(self, *, dtr: bool | None = None, rts: bool | None = None) -> None:
            _ = (dtr, rts)
            raise TransportError("ioctl failed")

    err_tx = _ErrLinesTransport()
    await err_tx.open()
    try:
        with pytest.raises(BootloaderEntryError, match="ESP app reset failed"):
            await auto_classic.reset_to_app(err_tx)
    finally:
        await err_tx.close(clear_lines=False)

    async def _fail_one(_t: ByteTransport) -> None:
        raise BootloaderEntryError("first failed")

    async def _fail_two(_t: ByteTransport) -> None:
        raise BootloaderEntryError("second failed")

    fb = FallbackReset((CallbackReset(_fail_one), CallbackReset(_fail_two)))
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="second failed"):
            await fb.invoke(tx)
