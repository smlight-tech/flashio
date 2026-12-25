# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Tests for cross-platform USB serial device descriptor identity helpers."""

from __future__ import annotations

import builtins
import ctypes
import sys
import types
import uuid
from pathlib import Path
from typing import Any

import pytest

from flashio import (
    TransportError,
    UsbDeviceInfo,
    read_usb_device_info,
    read_usb_product_name,
    usb_product_name,
)
from flashio.usb import _BUS_REPORTED_DEVICE_DESC_GUID, _BUS_REPORTED_DEVICE_DESC_PID, _windows_bus_reported_name


def _make_fake_cfgmgr32(
    *,
    locate_status: int = 0,
    prop_status: int = 0,
    devinst: int = 0x1234,
    reported_name: str = "SMLIGHT SLZB-07Mg24",
) -> tuple[types.SimpleNamespace, dict[str, Any]]:
    """Build a fake Win32 cfgmgr32 DLL that asserts the exact CM_Get_DevNode_PropertyW ABI."""
    recorded: dict[str, Any] = {}

    class _LocateFunc:
        argtypes: list[Any]
        restype: Any

        def __call__(self, node_ptr: Any, instance_id: str, flags: int) -> int:
            recorded["locate_instance_id"] = instance_id
            recorded["locate_flags"] = flags
            if locate_status == 0:
                node_ptr._obj.value = devinst
            return locate_status

    class _GetPropFunc:
        argtypes: list[Any]
        restype: Any

        def __call__(
            self,
            dn_devinst: Any,
            prop_key_ptr: Any,
            prop_type_ptr: Any,
            buf: Any,
            size_ptr: Any,
            flags: int,
        ) -> int:
            # Verify DEVINST is passed BY VALUE (c_uint32), never as a pointer.
            assert self.argtypes[0] is ctypes.c_uint32
            assert isinstance(dn_devinst, ctypes.c_uint32)
            recorded["prop_devinst"] = dn_devinst.value
            recorded["prop_guid"] = bytes(prop_key_ptr._obj.fmtid)
            recorded["prop_pid"] = prop_key_ptr._obj.pid
            recorded["prop_flags"] = flags
            if prop_status == 0:
                prop_type_ptr._obj.value = 18  # DEVPROP_TYPE_STRING
                buf.value = reported_name
                size_ptr._obj.value = (len(reported_name) + 1) * 2
            return prop_status

    cfgmgr = types.SimpleNamespace(
        CM_Locate_DevNodeW=_LocateFunc(),
        CM_Get_DevNode_PropertyW=_GetPropFunc(),
    )
    return types.SimpleNamespace(cfgmgr32=cfgmgr), recorded


@pytest.mark.skipif(sys.platform == "win32", reason="Linux sysfs symlink hierarchy test")
def test_read_usb_device_info_from_sysfs_and_by_id_symlink(tmp_path: Path) -> None:
    # Realistic Linux sysfs hierarchy: idVendor/idProduct/product live on the USB device dir (1-1),
    # while /sys/class/tty/ttyUSB0/device points to the child interface/tty dir (1-1:1.0/ttyUSB0).
    usb_dev = tmp_path / "sys" / "devices" / "usb1" / "1-1"
    tty_iface = usb_dev / "1-1:1.0" / "ttyUSB0"
    tty_iface.mkdir(parents=True)
    (usb_dev / "idVendor").write_text("10c4\n", encoding="utf-8")
    (usb_dev / "idProduct").write_text("ea60\n", encoding="utf-8")
    (usb_dev / "serial").write_text("AABBCCDD\n", encoding="utf-8")
    (usb_dev / "manufacturer").write_text("SMLIGHT\n", encoding="utf-8")
    (usb_dev / "product").write_text("SMLIGHT SLZB-07Mg24\n", encoding="utf-8")

    # Malformed idVendor on the interface node must be skipped cleanly in favour of parent USB device.
    (usb_dev / "1-1:1.0" / "idVendor").write_text("not-hex\n", encoding="utf-8")
    (usb_dev / "1-1:1.0" / "idProduct").write_text("ea60\n", encoding="utf-8")

    class_tty = tmp_path / "sys" / "class" / "tty" / "ttyUSB0"
    class_tty.mkdir(parents=True)
    (class_tty / "device").symlink_to(tty_iface, target_is_directory=True)

    dev_node = tmp_path / "dev" / "ttyUSB0"
    dev_node.parent.mkdir(parents=True)
    dev_node.touch()
    by_id = tmp_path / "dev" / "serial" / "by-id" / "usb-SMLIGHT_SLZB-07Mg24-if00-port0"
    by_id.parent.mkdir(parents=True)
    by_id.symlink_to(dev_node)

    info = read_usb_device_info(by_id, sysfs_root=tmp_path / "sys")
    assert info == UsbDeviceInfo(
        port=str(by_id),
        vid=0x10C4,
        pid=0xEA60,
        serial_number="AABBCCDD",
        manufacturer="SMLIGHT",
        product_name="SMLIGHT SLZB-07Mg24",
    )
    assert info.model == "SMLIGHT SLZB-07Mg24"
    assert read_usb_product_name(by_id, sysfs_root=tmp_path / "sys") == "SMLIGHT SLZB-07Mg24"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX symlink tests")
def test_sysfs_symlink_loop_and_pyserial_realpath_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_dir = tmp_path / "sys" / "class" / "tty" / "ttyLOOP0"
    loop_dir.mkdir(parents=True)
    loop_link = loop_dir / "device"
    loop_link.symlink_to(loop_link)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", types.SimpleNamespace(comports=lambda: []))
    with pytest.raises(TransportError, match="No USB serial port found"):
        read_usb_device_info("/dev/ttyLOOP0", sysfs_root=tmp_path / "sys")

    real_dev = tmp_path / "ttyUSB5"
    real_dev.touch()
    link_dev = tmp_path / "by-id-ttyUSB5"
    link_dev.symlink_to(real_dev)
    linked_port = types.SimpleNamespace(
        device=str(real_dev),
        vid=0x10C4,
        pid=0xEA60,
        serial_number="LINK1",
        manufacturer="SMLIGHT",
        product="SMLIGHT SLZB-07Mg24",
    )
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", types.SimpleNamespace(comports=lambda: [linked_port]))
    assert read_usb_device_info(link_dev, sysfs_root=tmp_path / "missing").serial_number == "LINK1"


@pytest.mark.parametrize(
    ("vid", "pid", "manufacturer", "product"),
    [
        (0x10C4, 0xEA60, "SMLIGHT", "SMLIGHT SLZB-07p7"),
        (0x10C4, 0xEA70, "Silicon Labs", "CP2105 Dual USB to UART Bridge"),
        (0x1A86, 0x55D4, "wch.cn", "USB Single Serial"),
        (0x303A, 0x1001, "Espressif", "USB JTAG/serial debug unit"),
        (0x0403, 0x6001, "FTDI", None),
    ],
)
def test_read_usb_device_info_from_pyserial_across_bridges(
    monkeypatch: pytest.MonkeyPatch,
    vid: int,
    pid: int,
    manufacturer: str,
    product: str | None,
) -> None:
    monkeypatch.setattr(sys, "platform", "darwin")
    port = types.SimpleNamespace(
        device="/dev/cu.usbserial-0001",
        vid=vid,
        pid=pid,
        serial_number="0001",
        manufacturer=manufacturer,
        product=product,
    )
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", types.SimpleNamespace(comports=lambda: [port]))

    info = read_usb_device_info("/dev/cu.usbserial-0001", sysfs_root=Path("/nonexistent"))
    assert info == UsbDeviceInfo(
        port="/dev/cu.usbserial-0001",
        vid=vid,
        pid=pid,
        serial_number="0001",
        manufacturer=manufacturer,
        product_name=product,
    )
    assert info.model == product


@pytest.mark.parametrize("query_port", ["COM12", "com12", r"\\.\COM12", r"\\.\com12"])
def test_windows_bus_reported_name_abi_and_com_port_matching(
    monkeypatch: pytest.MonkeyPatch,
    query_port: str,
) -> None:
    fake_windll, recorded = _make_fake_cfgmgr32(
        devinst=0xABCD,
        reported_name="SMLIGHT SLZB-07Mg24",
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", fake_windll, raising=False)
    port = types.SimpleNamespace(
        device="COM12",
        vid=0x10C4,
        pid=0xEA60,
        serial_number="7048b7be",
        manufacturer="Silicon Labs",
        product=None,
    )
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", types.SimpleNamespace(comports=lambda: [port]))

    info = read_usb_device_info(query_port)
    assert info == UsbDeviceInfo(
        port=query_port,
        vid=0x10C4,
        pid=0xEA60,
        serial_number="7048b7be",
        manufacturer="Silicon Labs",
        product_name="SMLIGHT SLZB-07Mg24",
    )
    assert recorded["locate_instance_id"] == r"USB\VID_10C4&PID_EA60\7048b7be"
    assert recorded["prop_devinst"] == 0xABCD
    assert recorded["prop_guid"] == uuid.UUID(_BUS_REPORTED_DEVICE_DESC_GUID).bytes_le
    assert recorded["prop_pid"] == _BUS_REPORTED_DEVICE_DESC_PID


def test_windows_bus_reported_name_error_and_missing_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "win32")

    # Missing windll -> None
    monkeypatch.delattr(ctypes, "windll", raising=False)
    assert _windows_bus_reported_name(r"USB\VID_10C4&PID_EA60\0001") is None

    # Missing VID/PID/serial -> None without calling cfgmgr32
    assert usb_product_name(None, 0xEA60, "0001", "ignored") is None
    assert usb_product_name(0x10C4, None, "0001", "ignored") is None
    assert usb_product_name(0x10C4, 0xEA60, None, "ignored") is None

    # CM_Locate_DevNodeW failure -> None
    fail_locate, _ = _make_fake_cfgmgr32(locate_status=0x0D)
    monkeypatch.setattr(ctypes, "windll", fail_locate, raising=False)
    assert usb_product_name(0x10C4, 0xEA60, "0001", "ignored") is None

    # CM_Get_DevNode_PropertyW failure -> None
    fail_prop, _ = _make_fake_cfgmgr32(prop_status=0x25)
    monkeypatch.setattr(ctypes, "windll", fail_prop, raising=False)
    assert usb_product_name(0x10C4, 0xEA60, "0001", "ignored") is None

    # Empty whitespace string -> normalized to None
    empty_prop, _ = _make_fake_cfgmgr32(reported_name="   ")
    monkeypatch.setattr(ctypes, "windll", empty_prop, raising=False)
    assert usb_product_name(0x10C4, 0xEA60, "0001", "ignored") is None


def test_usb_product_name_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    assert usb_product_name(0x10C4, 0xEA60, "0001", "  SMLIGHT SLZB-07p10  ") == "SMLIGHT SLZB-07p10"
    assert usb_product_name(0x10C4, 0xEA60, "0001", "   ") is None
    assert usb_product_name(0x10C4, 0xEA60, "0001", None) is None


def test_read_usb_device_info_error_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Empty port -> ValueError
    with pytest.raises(ValueError, match="non-empty"):
        read_usb_device_info("")

    # 2. Root path (empty tty_name) falls through cleanly to pyserial
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", types.SimpleNamespace(comports=lambda: []))
    with pytest.raises(TransportError, match="No USB serial port found"):
        read_usb_device_info("/", sysfs_root=tmp_path / "sys")

    # 3. Port without USB VID/PID (e.g. platform UART /dev/ttyS0) -> TransportError
    monkeypatch.setattr(sys, "platform", "darwin")
    uart = types.SimpleNamespace(device="/dev/ttyS0", vid=None, pid=None)
    monkeypatch.setitem(sys.modules, "serial.tools.list_ports", types.SimpleNamespace(comports=lambda: [uart]))
    with pytest.raises(TransportError, match="no USB VID/PID"):
        read_usb_device_info("/dev/ttyS0", sysfs_root=Path("/nonexistent"))

    # 4. Unknown port -> TransportError
    with pytest.raises(TransportError, match="No USB serial port found"):
        read_usb_device_info("/dev/ttyUSB99", sysfs_root=Path("/nonexistent"))

    # 5. Missing pyserial -> TransportError
    monkeypatch.delitem(sys.modules, "serial.tools.list_ports", raising=False)
    monkeypatch.delitem(sys.modules, "serial.tools", raising=False)
    real_import = builtins.__import__

    def _no_serial(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "serial.tools" or name.startswith("serial."):
            raise ModuleNotFoundError("No module named 'serial'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_serial)
    with pytest.raises(TransportError, match="pyserial is required"):
        read_usb_device_info("/dev/ttyUSB0", sysfs_root=Path("/nonexistent"))
