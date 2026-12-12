# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for Windows CP210x GPIO latch reset via runtime-loaded CP210xRuntime.dll."""

from __future__ import annotations

import asyncio
import ctypes
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from flashio import (
    SLZB07_GPIO_PATTERN,
    BootloaderEntryError,
    Cp210xReset,
    GpioPattern,
    MemoryTransport,
    WireTapTransport,
)
from flashio.reset._cp210x_win import (
    DEFAULT_CP210X_RUNTIME_DLL,
    load_cp210x_runtime_dll,
    normalize_windows_com_port,
    pins_to_latch_mask,
)


def _install_fake_win32(
    monkeypatch: pytest.MonkeyPatch,
    recorded: dict[str, Any],
    *,
    write_status: int = 0x00,
    fail_on_write_call: int | None = None,
    fail_write_status: int = 0x03,
    dll_load_error: OSError | None = None,
    missing_export: bool = False,
    create_file_handle: int = 0x1234,
    last_error: int = 5,
) -> None:
    monkeypatch.setattr(sys, "platform", "win32")

    class _WriteLatchFunc:
        def __init__(self) -> None:
            self.argtypes: list[Any] = []
            self.restype: Any = None
            self._calls = 0

        def __call__(self, handle: Any, mask: int, latch: int) -> int:
            self._calls += 1
            raw_handle = handle.value if isinstance(handle, ctypes.c_void_p) else int(handle)
            entry = (raw_handle, int(mask), int(latch))
            recorded.setdefault("writes", []).append(entry)
            recorded.setdefault("events", []).append(("write", *entry))
            if fail_on_write_call is not None and self._calls == fail_on_write_call:
                return fail_write_status
            return write_status

    class _FakeDll:
        def __init__(self, path: str) -> None:
            if dll_load_error is not None:
                raise dll_load_error
            recorded["dll_path"] = path
            if not missing_export:
                self.CP210xRT_WriteLatch = _WriteLatchFunc()

    class _CreateFileW:
        def __init__(self) -> None:
            self.argtypes: list[Any] = []
            self.restype: Any = None

        def __call__(self, device_path: str, *_args: Any) -> int:
            recorded.setdefault("opened", []).append(device_path)
            return create_file_handle

    class _CloseHandle:
        def __init__(self) -> None:
            self.argtypes: list[Any] = []
            self.restype: Any = None

        def __call__(self, handle: Any) -> int:
            raw_handle = handle.value if isinstance(handle, ctypes.c_void_p) else int(handle)
            recorded.setdefault("closed", []).append(raw_handle)
            recorded.setdefault("events", []).append(("close", raw_handle))
            return 1

    kernel32 = types.SimpleNamespace(CreateFileW=_CreateFileW(), CloseHandle=_CloseHandle())
    monkeypatch.setattr(ctypes, "WinDLL", _FakeDll, raising=False)
    monkeypatch.setattr(ctypes, "windll", types.SimpleNamespace(kernel32=kernel32), raising=False)
    monkeypatch.setattr(ctypes, "GetLastError", lambda: last_error, raising=False)


def test_normalize_windows_com_port_and_pins_to_latch_mask() -> None:
    assert normalize_windows_com_port("COM3") == r"\\.\COM3"
    assert normalize_windows_com_port("com12") == r"\\.\COM12"
    assert normalize_windows_com_port(r"\\.\COM12") == r"\\.\COM12"
    assert normalize_windows_com_port(Path("COM7")) == r"\\.\COM7"

    for bad in ("", "COM", "/dev/ttyUSB0", "COM3 ", "LPT1"):
        with pytest.raises(BootloaderEntryError, match="Invalid Windows COM port"):
            normalize_windows_com_port(bad)

    assert [pins_to_latch_mask(step.pins) for step in SLZB07_GPIO_PATTERN] == [
        (0x0030, 0x0030),
        (0x0030, 0x0000),
        (0x0030, 0x0010),
        (0x0030, 0x0030),
    ]
    for bad_pin in (-1, 16, True):
        with pytest.raises(BootloaderEntryError, match="out of range"):
            pins_to_latch_mask({bad_pin: True})


async def test_cp210x_win_reuses_open_serial_handle_and_drives_slzb07_pattern(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, Any] = {}
    _install_fake_win32(monkeypatch, recorded)

    class _FakeWinSerialTransport(MemoryTransport):
        def __init__(self, url: str, handle: int) -> None:
            super().__init__()
            self.url = url
            self._transport = types.SimpleNamespace(serial=types.SimpleNamespace(_port_handle=handle))

    fast_pattern = tuple(GpioPattern(pins=step.pins, delay_s=0.0) for step in SLZB07_GPIO_PATTERN)
    strategy = Cp210xReset(steps=fast_pattern, settle_delay_s=0.0)

    inner = _FakeWinSerialTransport("COM12", 0xCAFE)
    async with WireTapTransport(inner) as tapped:
        inner.feed_rx(b"stale")
        await strategy.invoke(tapped)
        with pytest.raises(TimeoutError):
            await tapped.read(1, timeout=0.01)

    assert recorded["dll_path"] == DEFAULT_CP210X_RUNTIME_DLL
    assert "opened" not in recorded
    assert "closed" not in recorded
    assert recorded["writes"] == [
        (0xCAFE, 0x0030, 0x0030),
        (0xCAFE, 0x0030, 0x0000),
        (0xCAFE, 0x0030, 0x0010),
        (0xCAFE, 0x0030, 0x0030),
    ]


async def test_cp210x_win_opens_and_closes_com_port_with_custom_dll_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: dict[str, Any] = {}
    _install_fake_win32(monkeypatch, recorded, create_file_handle=0xBEEF)

    fast_pattern = tuple(GpioPattern(pins=step.pins, delay_s=0.0) for step in SLZB07_GPIO_PATTERN)
    strategy = Cp210xReset(
        port="COM12",
        steps=fast_pattern,
        settle_delay_s=0.0,
        dll_path=Path(r"C:\Tools\CP210xRuntime.dll"),
    )
    async with MemoryTransport() as tx:
        await strategy.invoke(tx)

    assert recorded["dll_path"] == r"C:\Tools\CP210xRuntime.dll"
    assert recorded["opened"] == [r"\\.\COM12"]
    assert recorded["closed"] == [0xBEEF]
    assert recorded["writes"] == [
        (0xBEEF, 0x0030, 0x0030),
        (0xBEEF, 0x0030, 0x0000),
        (0xBEEF, 0x0030, 0x0010),
        (0xBEEF, 0x0030, 0x0030),
    ]

    # Also auto-extracts COM port from transport.url when no open handle exists.
    recorded2: dict[str, Any] = {}
    _install_fake_win32(monkeypatch, recorded2, create_file_handle=0x5678)

    class _UrlOnlyTransport(MemoryTransport):
        def __init__(self, url: str) -> None:
            super().__init__()
            self.url = url

    strategy2 = Cp210xReset(steps=fast_pattern, settle_delay_s=0.0)
    async with _UrlOnlyTransport("COM3") as tx:
        await strategy2.invoke(tx)
    assert recorded2["opened"] == [r"\\.\COM3"]
    assert recorded2["closed"] == [0x5678]


async def test_cp210x_win_error_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    fast_pattern = tuple(GpioPattern(pins=step.pins, delay_s=0.0) for step in SLZB07_GPIO_PATTERN)

    # 1. Missing CP210xRuntime.dll -> BootloaderEntryError.
    _install_fake_win32(monkeypatch, {}, dll_load_error=OSError("module not found"))
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="CP210xRuntime\\.dll"):
            await Cp210xReset(port="COM3", steps=fast_pattern, settle_delay_s=0.0).invoke(tx)

    # 2. DLL missing CP210xRT_WriteLatch export -> BootloaderEntryError.
    _install_fake_win32(monkeypatch, {}, missing_export=True)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="does not export CP210xRT_WriteLatch"):
            await Cp210xReset(port="COM3", steps=fast_pattern, settle_delay_s=0.0).invoke(tx)

    # 3. Non-zero CP210x_STATUS -> BootloaderEntryError and still closes handle.
    recorded_fail: dict[str, Any] = {}
    _install_fake_win32(monkeypatch, recorded_fail, write_status=0x03, create_file_handle=0x7777)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="CP210x_DEVICE_IO_FAILED"):
            await Cp210xReset(port="COM3", steps=fast_pattern, settle_delay_s=0.0).invoke(tx)
    assert recorded_fail["closed"] == [0x7777]

    # 4. CreateFileW failure (INVALID_HANDLE_VALUE) -> BootloaderEntryError with Win32 error.
    invalid_handle = ctypes.c_void_p(-1).value
    assert invalid_handle is not None
    _install_fake_win32(monkeypatch, {}, create_file_handle=invalid_handle, last_error=5)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="Win32 error 5"):
            await Cp210xReset(port="COM3", steps=fast_pattern, settle_delay_s=0.0).invoke(tx)

    # 5. Missing both open handle and COM port -> BootloaderEntryError.
    _install_fake_win32(monkeypatch, {})
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="open SerialTransport handle or an explicit COM port"):
            await Cp210xReset(steps=fast_pattern, settle_delay_s=0.0).invoke(tx)

    # 6. Constructor validation for empty dll_path and slzb07(dll_path=...).
    with pytest.raises(ValueError, match="non-empty"):
        Cp210xReset(dll_path="")
    slzb07 = Cp210xReset.slzb07(port="COM5", dll_path="custom.dll")
    assert slzb07.dll_path == "custom.dll"

    # 7. Non-Windows host without ctypes.WinDLL -> BootloaderEntryError.
    monkeypatch.delattr(ctypes, "WinDLL", raising=False)
    with pytest.raises(BootloaderEntryError, match="only available on Windows"):
        load_cp210x_runtime_dll()


async def test_cp210x_win_restores_idle_latch_before_close_on_failure_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Mid-pattern WriteLatch failure on call 3 restores idle-high (0x30, 0x30) before CloseHandle.
    recorded_fail: dict[str, Any] = {}
    handle = 0xABCD
    _install_fake_win32(
        monkeypatch,
        recorded_fail,
        fail_on_write_call=3,
        fail_write_status=0x03,
        create_file_handle=handle,
    )
    fast_pattern = tuple(GpioPattern(pins=step.pins, delay_s=0.0) for step in SLZB07_GPIO_PATTERN)
    async with MemoryTransport() as tx:
        with pytest.raises(BootloaderEntryError, match="CP210x_DEVICE_IO_FAILED"):
            await Cp210xReset(port="COM4", steps=fast_pattern, settle_delay_s=0.0).invoke(tx)

    assert recorded_fail["closed"] == [handle]
    assert recorded_fail["events"] == [
        ("write", handle, 0x0030, 0x0030),
        ("write", handle, 0x0030, 0x0000),
        ("write", handle, 0x0030, 0x0010),
        ("write", handle, 0x0030, 0x0030),
        ("close", handle),
    ]

    # 2. CancelledError during a step delay also restores idle-high (0x30, 0x30) before CloseHandle.
    recorded_cancel: dict[str, Any] = {}
    cancel_handle = 0xD00D
    _install_fake_win32(monkeypatch, recorded_cancel, create_file_handle=cancel_handle)
    slow_pattern = (
        GpioPattern(pins={4: True, 5: True}, delay_s=0.0),
        GpioPattern(pins={4: False, 5: False}, delay_s=10.0),
        GpioPattern(pins={4: True, 5: False}, delay_s=0.0),
        GpioPattern(pins={4: True, 5: True}, delay_s=0.0),
    )
    async with MemoryTransport() as tx:
        task = asyncio.create_task(Cp210xReset(port="COM4", steps=slow_pattern, settle_delay_s=0.0).invoke(tx))
        async with asyncio.timeout(1.0):
            while len(recorded_cancel.get("writes", [])) < 2:
                await asyncio.sleep(0.005)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert recorded_cancel["closed"] == [cancel_handle]
    assert recorded_cancel["events"] == [
        ("write", cancel_handle, 0x0030, 0x0030),
        ("write", cancel_handle, 0x0030, 0x0000),
        ("write", cancel_handle, 0x0030, 0x0030),
        ("close", cancel_handle),
    ]
