# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Windows CP210x GPIO latch helper via lazy runtime-loaded ``CP210xRuntime.dll``.

Uses the Silicon Labs AN223 ``CP210xRT_WriteLatch(HANDLE, WORD mask, WORD latch)``
API loaded at runtime via ``ctypes.WinDLL`` — zero bundled binary blobs.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import os
import re
from collections.abc import Mapping
from typing import Any

from flashio.errors import BootloaderEntryError, TransportError
from flashio.transport.base import ByteTransport

__all__ = [
    "CP210X_STATUS_NAMES",
    "CP210X_SUCCESS",
    "DEFAULT_CP210X_RUNTIME_DLL",
    "execute_cp210x_win_patterns",
    "load_cp210x_runtime_dll",
    "normalize_windows_com_port",
    "pins_to_latch_mask",
]

DEFAULT_CP210X_RUNTIME_DLL = "CP210xRuntime.dll"

# Silicon Labs AN223 CP210xRuntimeDLL.h status codes.
CP210X_SUCCESS = 0x00
CP210X_STATUS_NAMES: Mapping[int, str] = {
    0x00: "CP210x_SUCCESS",
    0x01: "CP210x_INVALID_HANDLE",
    0x02: "CP210x_INVALID_PARAMETER",
    0x03: "CP210x_DEVICE_IO_FAILED",
    0x04: "CP210x_FUNCTION_NOT_SUPPORTED",
    0x05: "CP210x_GLOBAL_DATA_ERROR",
    0x06: "CP210x_FILE_ERROR",
    0x08: "CP210x_COMMAND_FAILED",
    0x09: "CP210x_INVALID_ACCESS_TYPE",
    0xFF: "CP210x_DEVICE_NOT_FOUND",
}

# Win32 CreateFileW constants.
_GENERIC_READ = 0x80000000
_GENERIC_WRITE = 0x40000000
_OPEN_EXISTING = 3
_FILE_ATTRIBUTE_NORMAL = 0x00000080
_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

_COM_PORT_RE = re.compile(r"^(?:\\\\\.\\)?(COM\d+)$", re.IGNORECASE)


def normalize_windows_com_port(port: str | os.PathLike[str]) -> str:
    """Normalize ``COMx`` / ``\\\\.\\COMx`` to the Win32 device namespace ``\\\\.\\COMx``."""
    raw = os.fspath(port)
    match = _COM_PORT_RE.match(raw)
    if match is None:
        raise BootloaderEntryError(f"Invalid Windows COM port name: {raw!r} (expected 'COMx' or '\\\\.\\COMx')")
    return f"\\\\.\\{match.group(1).upper()}"


def pins_to_latch_mask(pins: Mapping[int, bool]) -> tuple[int, int]:
    """Convert a ``{pin_index: high}`` mapping into AN223 ``(mask, latch)`` 16-bit words."""
    mask = 0
    latch = 0
    for pin, state in pins.items():
        if isinstance(pin, bool) or pin < 0 or pin > 15:
            raise BootloaderEntryError(f"CP210x GPIO pin index out of range 0..15: {pin!r}")
        bit = 1 << pin
        mask |= bit
        if state:
            latch |= bit
    return mask, latch


def load_cp210x_runtime_dll(dll_path: str | os.PathLike[str] | None = None) -> Any:
    """Lazily load ``CP210xRuntime.dll`` via ``ctypes.WinDLL`` and configure ``CP210xRT_WriteLatch``."""
    win_dll_cls = getattr(ctypes, "WinDLL", None)
    if win_dll_cls is None:
        raise BootloaderEntryError("ctypes.WinDLL is only available on Windows")

    target = os.fspath(dll_path) if dll_path is not None else DEFAULT_CP210X_RUNTIME_DLL
    try:
        dll = win_dll_cls(target)
    except OSError as err:
        raise BootloaderEntryError(
            f"Failed to load {target!r} for Windows CP210x GPIO reset; "
            "install Silicon Labs CP210xRuntime.dll (AN223) or pass dll_path=...: "
            f"{err}"
        ) from err

    write_latch = getattr(dll, "CP210xRT_WriteLatch", None)
    if write_latch is None:
        raise BootloaderEntryError(f"{target!r} does not export CP210xRT_WriteLatch")
    write_latch.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
    write_latch.restype = ctypes.c_int
    return dll


def _extract_win32_handle(transport: ByteTransport) -> int | None:
    """Return an existing open Win32 ``HANDLE`` from a wrapped ``SerialTransport``, if any."""
    current: object = transport
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        inner_transport = getattr(current, "_transport", None)
        serial_dev = getattr(inner_transport, "serial", None) if inner_transport is not None else None
        raw_handle = getattr(serial_dev, "_port_handle", None) if serial_dev is not None else None
        if (
            isinstance(raw_handle, int)
            and not isinstance(raw_handle, bool)
            and raw_handle not in (0, _INVALID_HANDLE_VALUE)
        ):
            return raw_handle
        if isinstance(raw_handle, ctypes.c_void_p) and raw_handle.value not in (None, 0, _INVALID_HANDLE_VALUE):
            return int(raw_handle.value)
        inner = getattr(current, "inner", None)
        if inner is None:
            break
        current = inner
    return None


def _get_kernel32() -> Any:
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        raise BootloaderEntryError("ctypes.windll.kernel32 is only available on Windows")
    kernel32 = windll.kernel32
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    return kernel32


def _open_com_handle(port: str) -> tuple[Any, int]:
    device_path = normalize_windows_com_port(port)
    kernel32 = _get_kernel32()
    handle = kernel32.CreateFileW(
        device_path,
        _GENERIC_READ | _GENERIC_WRITE,
        0,
        None,
        _OPEN_EXISTING,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle in (None, 0, _INVALID_HANDLE_VALUE):
        get_last_error = getattr(ctypes, "GetLastError", None) or getattr(ctypes, "get_last_error", None)
        err_code = int(get_last_error()) if callable(get_last_error) else 0
        raise BootloaderEntryError(
            f"Failed to open Windows COM port {device_path!r} for CP210x GPIO reset (Win32 error {err_code})"
        )
    return kernel32, int(handle)


def _write_latch(dll: Any, handle: int, mask: int, latch: int, port_label: str) -> None:
    status = int(dll.CP210xRT_WriteLatch(ctypes.c_void_p(handle), mask, latch))
    if status != CP210X_SUCCESS:
        name = CP210X_STATUS_NAMES.get(status, f"0x{status:02X}")
        raise BootloaderEntryError(
            f"CP210xRT_WriteLatch(mask=0x{mask:04X}, latch=0x{latch:04X}) failed on {port_label!r}: "
            f"{name} (0x{status:02X})"
        )


async def execute_cp210x_win_patterns(
    patterns: tuple[Any, ...],
    transport: ByteTransport,
    *,
    port: str | None,
    dll_path: str | os.PathLike[str] | None = None,
    settle_delay_s: float = 0.1,
) -> None:
    """Execute a GPIO pattern sequence on Windows via ``CP210xRuntime.dll``."""
    dll = await asyncio.to_thread(load_cp210x_runtime_dll, dll_path)
    existing_handle = _extract_win32_handle(transport)
    kernel32: Any = None
    owned_handle: int | None = None
    handle: int | None = None
    port_label = port or "<open COM handle>"
    idle_latch: tuple[int, int] | None = None
    latch_attempted = False
    pattern_completed = False

    try:
        if existing_handle is not None:
            handle = existing_handle
        else:
            if port is None:
                raise BootloaderEntryError(
                    "Windows CP210x GPIO reset requires an open SerialTransport handle or an explicit COM port"
                )
            port_label = normalize_windows_com_port(port)
            kernel32, opened_handle = await asyncio.to_thread(_open_com_handle, port_label)
            owned_handle = opened_handle
            handle = opened_handle

        for pattern in patterns:
            mask, latch = pins_to_latch_mask(pattern.pins)
            if idle_latch is None:
                idle_latch = (mask, latch)
            latch_attempted = True
            await asyncio.to_thread(_write_latch, dll, handle, mask, latch, port_label)
            if pattern.delay_s > 0:
                await asyncio.sleep(pattern.delay_s)
        pattern_completed = True
    except BootloaderEntryError:
        raise
    except (OSError, ValueError, TransportError) as err:
        raise BootloaderEntryError(f"Windows CP210x GPIO reset on {port_label!r} failed: {err}") from err
    finally:
        if handle is not None and latch_attempted and not pattern_completed and idle_latch is not None:
            restore_mask, restore_val = idle_latch
            with contextlib.suppress(BootloaderEntryError, OSError):
                await asyncio.to_thread(_write_latch, dll, handle, restore_mask, restore_val, port_label)
        if owned_handle is not None and kernel32 is not None:
            await asyncio.to_thread(kernel32.CloseHandle, ctypes.c_void_p(owned_handle))

    if settle_delay_s > 0:
        await asyncio.sleep(settle_delay_s)
    try:
        await transport.clear_rx()
    except (OSError, TransportError) as err:
        raise BootloaderEntryError(f"Failed to clear RX buffer after Windows CP210x GPIO reset: {err}") from err
