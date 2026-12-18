# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""Async transports."""

from __future__ import annotations

import os

from flashio.errors import TransportError

from .base import ByteTransport, RxBuffer, SerialControl, Transport
from .memory import MemoryTransport
from .serial import SerialTransport, high_resolution_timer
from .tap import SerialWireTapTransport, WireTapTransport, wire_tap
from .tcp import TcpTransport
from .webserial import SerialWebSerialTransport, WebSerialTransport

__all__ = [
    "ByteTransport",
    "MemoryTransport",
    "RxBuffer",
    "SerialControl",
    "SerialTransport",
    "SerialWebSerialTransport",
    "SerialWireTapTransport",
    "TcpTransport",
    "Transport",
    "WebSerialTransport",
    "WireTapTransport",
    "high_resolution_timer",
    "transport_from_url",
    "wire_tap",
]


def transport_from_url(
    url: str | os.PathLike[str],
    *,
    baudrate: int = 115200,
    rtscts: bool = False,
    xonxoff: bool = False,
    initial_dtr: bool | None = None,
    initial_rts: bool | None = None,
    connect_timeout: float = 5.0,
    nodelay: bool = True,
    keepalive: bool = True,
) -> SerialTransport | TcpTransport:
    """Construct a :class:`TcpTransport` or :class:`SerialTransport` from a URL or device path.

    ``socket://host:port`` and ``tcp://host:port`` dispatch to :meth:`TcpTransport.from_uri`;
    local device paths (``/dev/...``), Windows ``COMx`` ports, and pyserial URLs dispatch to
    :class:`SerialTransport`.
    """
    raw = os.fspath(url)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("url must be a non-empty string or path")
    if raw != raw.strip():
        raise TransportError(f"Transport URL must not contain leading or trailing whitespace: {raw!r}")
    if raw.lower().startswith(("socket://", "tcp://")):
        return TcpTransport.from_uri(
            raw,
            connect_timeout=connect_timeout,
            nodelay=nodelay,
            keepalive=keepalive,
        )
    return SerialTransport(
        raw,
        baudrate=baudrate,
        rtscts=rtscts,
        xonxoff=xonxoff,
        initial_dtr=initial_dtr,
        initial_rts=initial_rts,
    )
