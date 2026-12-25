# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Cross-platform USB serial device descriptor identity helpers."""

from __future__ import annotations

import ctypes
import os
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from flashio.errors import TransportError

__all__ = [
    "UsbDeviceInfo",
    "read_usb_device_info",
    "read_usb_product_name",
    "usb_product_name",
]

# DEVPKEY_Device_BusReportedDeviceDesc ({540b947e-8b40-45bc-a8a2-6a0b894cbda2}, 4)
_BUS_REPORTED_DEVICE_DESC_GUID = "540b947e-8b40-45bc-a8a2-6a0b894cbda2"
_BUS_REPORTED_DEVICE_DESC_PID = 4
_CR_SUCCESS = 0
_NAME_BUFFER_BYTES = 512


@dataclass(frozen=True, slots=True)
class UsbDeviceInfo:
    """USB descriptor identity exposed by the OS for a serial port."""

    port: str
    vid: int
    pid: int
    serial_number: str | None
    manufacturer: str | None
    product_name: str | None

    @property
    def model(self) -> str | None:
        """Return the USB product string (often programmed with the device model)."""
        return self.product_name


def _read_text(path: Path) -> str | None:
    try:
        value = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    return value or None


def _normalize_str(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sysfs_usb_info(port: str, sysfs_root: Path) -> tuple[int, int, str | None, str | None, str | None] | None:
    resolved = Path(os.path.realpath(port))
    tty_name = resolved.name
    if not tty_name:
        return None
    device = sysfs_root / "class" / "tty" / tty_name / "device"
    start = Path(os.path.realpath(device))
    for node in (start, *start.parents):
        vid_text = _read_text(node / "idVendor")
        pid_text = _read_text(node / "idProduct")
        if vid_text is None or pid_text is None:
            continue
        try:
            vid = int(vid_text, 16)
            pid = int(pid_text, 16)
        except ValueError:
            continue
        return (
            vid,
            pid,
            _read_text(node / "serial"),
            _read_text(node / "manufacturer"),
            _read_text(node / "product"),
        )
    return None


def _port_matches(device: str, raw_port: str, resolved_port: str) -> bool:
    if device == raw_port or os.path.realpath(device) == resolved_port:
        return True
    if sys.platform == "win32":
        norm_dev = device.removeprefix("\\\\.\\").casefold()
        norm_port = raw_port.removeprefix("\\\\.\\").casefold()
        return norm_dev == norm_port
    else:
        return False


def _windows_bus_reported_name(instance_id: str) -> str | None:
    """Query Win32 ``DEVPKEY_Device_BusReportedDeviceDesc`` via ``cfgmgr32.dll``."""
    win_dll: Any = getattr(ctypes, "windll", None)
    if win_dll is None:
        return None

    class _DevPropKey(ctypes.Structure):
        _fields_ = [("fmtid", ctypes.c_byte * 16), ("pid", ctypes.c_uint32)]

    key = _DevPropKey(
        (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID(_BUS_REPORTED_DEVICE_DESC_GUID).bytes_le),
        _BUS_REPORTED_DEVICE_DESC_PID,
    )
    cfgmgr = win_dll.cfgmgr32
    locate = cfgmgr.CM_Locate_DevNodeW
    locate.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.c_wchar_p, ctypes.c_uint32]
    locate.restype = ctypes.c_uint32
    get_property = cfgmgr.CM_Get_DevNode_PropertyW
    get_property.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(_DevPropKey),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    get_property.restype = ctypes.c_uint32

    node = ctypes.c_uint32()
    if locate(ctypes.byref(node), instance_id, 0) != _CR_SUCCESS:
        return None
    prop_type = ctypes.c_uint32()
    buffer = ctypes.create_unicode_buffer(_NAME_BUFFER_BYTES // 2)
    size = ctypes.c_uint32(_NAME_BUFFER_BYTES)
    status = get_property(
        node,
        ctypes.byref(key),
        ctypes.byref(prop_type),
        buffer,
        ctypes.byref(size),
        0,
    )
    if status != _CR_SUCCESS:
        return None
    return _normalize_str(buffer.value)


def usb_product_name(
    vid: int | None,
    pid: int | None,
    serial_number: str | None,
    reported: str | None = None,
) -> str | None:
    """Resolve the USB product string reported by a device (e.g. ``"SMLIGHT SLZB-07Mg24"``).

    On Linux and macOS, returns *reported* (as provided by ``pyserial``). On Windows,
    ``pyserial`` exposes the driver's friendly name instead of the USB ``iProduct``
    descriptor, so this queries ``DEVPKEY_Device_BusReportedDeviceDesc`` via
    ``cfgmgr32.dll`` when *vid*, *pid*, and *serial_number* are present.
    """
    if sys.platform == "win32":
        if not (_is_int(vid) and _is_int(pid) and serial_number):
            return None
        return _windows_bus_reported_name(f"USB\\VID_{vid:04X}&PID_{pid:04X}\\{serial_number}")
    else:
        return _normalize_str(reported)


def read_usb_device_info(
    port: str | os.PathLike[str],
    *,
    sysfs_root: Path = Path("/sys"),
) -> UsbDeviceInfo:
    """Read OS-exposed USB descriptor identity for a serial *port*.

    On Linux, inspects sysfs first (walking from ``/sys/class/tty/<tty>/device`` to the
    enclosing USB device directory). On macOS, Windows, or when sysfs is unavailable,
    falls back to ``pyserial`` port enumeration (augmented with
    ``DEVPKEY_Device_BusReportedDeviceDesc`` on Windows).

    Raises:
        ValueError: *port* is empty.
        TransportError: *port* is not found, has no USB VID/PID identity, or ``pyserial`` is unavailable.
    """
    raw_port = os.fspath(port)
    if not raw_port:
        raise ValueError("Serial port path must be non-empty")

    if sys.platform != "win32":
        sysfs = _sysfs_usb_info(raw_port, sysfs_root)
        if sysfs is not None:
            vid, pid, serial_number, manufacturer, product_name = sysfs
            return UsbDeviceInfo(
                port=raw_port,
                vid=vid,
                pid=pid,
                serial_number=serial_number,
                manufacturer=manufacturer,
                product_name=product_name,
            )

    try:
        from serial.tools import list_ports
    except ModuleNotFoundError as err:
        raise TransportError("pyserial is required to enumerate USB serial devices") from err

    resolved_port = os.path.realpath(raw_port)
    for info in list_ports.comports():
        device = getattr(info, "device", None)
        if not isinstance(device, str) or not _port_matches(device, raw_port, resolved_port):
            continue
        info_vid = getattr(info, "vid", None)
        info_pid = getattr(info, "pid", None)
        if not _is_int(info_vid) or not _is_int(info_pid):
            raise TransportError(f"{raw_port!r} has no USB VID/PID identity")
        assert isinstance(info_vid, int) and isinstance(info_pid, int)
        serial_number = _normalize_str(getattr(info, "serial_number", None))
        manufacturer = _normalize_str(getattr(info, "manufacturer", None))
        reported_product = _normalize_str(getattr(info, "product", None))
        product_name = usb_product_name(info_vid, info_pid, serial_number, reported_product)
        return UsbDeviceInfo(
            port=raw_port,
            vid=info_vid,
            pid=info_pid,
            serial_number=serial_number,
            manufacturer=manufacturer,
            product_name=product_name,
        )

    raise TransportError(f"No USB serial port found for {raw_port!r}")


def read_usb_product_name(
    port: str | os.PathLike[str],
    *,
    sysfs_root: Path = Path("/sys"),
) -> str | None:
    """Read the USB product string (often the device model) for *port*, if present."""
    return read_usb_device_info(port, sysfs_root=sysfs_root).product_name
