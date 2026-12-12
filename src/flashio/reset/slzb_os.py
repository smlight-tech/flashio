# Copyright (c) 2026 SMLIGHT
# SPDX-License-Identifier: Apache-2.0

"""SLZB-OS v2/v3 HTTP out-of-band radio bootloader reset strategy."""

from __future__ import annotations

import asyncio
import base64
import http.client
from collections.abc import Callable

from wirespec.slzb import (
    SLZB_V3_MAX_CHIP_INDEX,
    SlzbHttpRequest,
    SlzbOsApiVersion,
    SlzbWireError,
    build_enter_bootloader_request,
    build_info_request,
    build_restart_radio_request,
    parse_action_response,
    parse_info_response,
)

from flashio._validation import (
    require_non_negative_float,
    require_non_negative_int,
    require_positive_float,
    require_positive_int,
)
from flashio.errors import BootloaderEntryError, TransportError
from flashio.transport.base import ByteTransport
from flashio.transport.tcp import unwrap_tcp_transport

__all__ = [
    "SlzbOsResetStrategy",
]

_MAX_RESPONSE_BYTES = 65536


def _validate_host(host: str) -> tuple[str, str]:
    """Validate host and return ``(connect_host, display_host)``.

    ``connect_host`` is unbracketed for ``http.client.HTTPConnection``;
    ``display_host`` wraps raw IPv6 literals in brackets.
    """
    if not isinstance(host, str) or not host:
        raise ValueError(f"host must be a non-empty string, got {host!r}")
    if any(ch.isspace() for ch in host):
        raise ValueError(f"host must not contain whitespace, got {host!r}")
    if "://" in host or "/" in host or "?" in host or "#" in host or "@" in host:
        raise ValueError(f"host must be a bare hostname or IP address without scheme or path, got {host!r}")

    if host.startswith("[") or host.endswith("]"):
        if not (host.startswith("[") and host.endswith("]")):
            raise ValueError(f"host has unmatched IPv6 brackets: {host!r}")
        inner = host[1:-1]
        if not inner or "[" in inner or "]" in inner or ":" not in inner:
            raise ValueError(f"host has invalid bracketed IPv6 address: {host!r}")
        return inner, host

    display = f"[{host}]" if ":" in host else host
    return host, display


def _build_basic_auth_header(username: str | None, password: str | None) -> str | None:
    if username is None:
        if password is not None:
            raise ValueError("password cannot be provided without username")
        return None
    if not isinstance(username, str) or not username:
        raise ValueError("username must be a non-empty string when provided")
    if ":" in username:
        raise ValueError("username must not contain ':'")
    if password is not None and not isinstance(password, str):
        raise ValueError("password must be a string or None")
    raw = f"{username}:{password or ''}".encode()
    token = base64.b64encode(raw).decode("ascii")
    return f"Basic {token}"


class SlzbOsResetStrategy:
    """Out-of-band HTTP reset strategy for SMLIGHT SLZB-OS v2 and v3 coordinators.

    Uses Python's stdlib :mod:`http.client` (no third-party HTTP dependencies)
    and ``wirespec.slzb`` for deterministic wire encoding and validation.
    """

    name: str = "slzb_os"

    def __init__(
        self,
        host: str,
        *,
        port: int = 80,
        chip_index: int = 0,
        api_version: SlzbOsApiVersion | None = None,
        username: str | None = None,
        password: str | None = None,
        timeout: float = 5.0,
        settle_s: float = 0.5,
    ) -> None:
        connect_host, display_host = _validate_host(host)
        validated_port = require_positive_int(port, "port")
        if validated_port > 65535:
            raise ValueError(f"port must be between 1 and 65535, got {port!r}")
        validated_chip_index = require_non_negative_int(chip_index, "chip_index")
        if api_version is not None and not isinstance(api_version, SlzbOsApiVersion):
            raise ValueError(f"api_version must be SlzbOsApiVersion or None, got {api_version!r}")
        if api_version is SlzbOsApiVersion.V1 and validated_chip_index != 0:
            raise ValueError(f"SLZB-OS v1 is single-radio and only supports chip_index=0, got {validated_chip_index}")
        if api_version is SlzbOsApiVersion.V3 and validated_chip_index > SLZB_V3_MAX_CHIP_INDEX:
            raise ValueError(f"SLZB-OS v3 supports chip_index 0..{SLZB_V3_MAX_CHIP_INDEX}, got {validated_chip_index}")
        validated_timeout = require_positive_float(timeout, "timeout")
        validated_settle_s = require_non_negative_float(settle_s, "settle_s")
        auth_header = _build_basic_auth_header(username, password)

        self._connect_host = connect_host
        self._display_host = display_host
        self._port = validated_port
        self._chip_index = validated_chip_index
        self._api_version = api_version
        self._detected_version: SlzbOsApiVersion | None = api_version
        self._auth_header = auth_header
        self._timeout = validated_timeout
        self._settle_s = validated_settle_s

    @property
    def host(self) -> str:
        """Target SLZB-OS host."""
        return self._connect_host

    @property
    def port(self) -> int:
        """Target SLZB-OS HTTP port."""
        return self._port

    @property
    def chip_index(self) -> int:
        """Target radio chip index (0 for primary radio)."""
        return self._chip_index

    @property
    def api_version(self) -> SlzbOsApiVersion | None:
        """Configured or detected SLZB-OS HTTP API version, if known."""
        return self._detected_version

    def __repr__(self) -> str:
        return (
            f"SlzbOsResetStrategy(host={self._display_host!r}, port={self._port}, "
            f"chip_index={self._chip_index}, api_version={self._detected_version!r})"
        )

    def _send_request_sync(self, request: SlzbHttpRequest) -> tuple[int, bytes]:
        headers: dict[str, str] = dict(request.headers)
        headers.setdefault("Connection", "close")
        if self._auth_header is not None:
            headers["Authorization"] = self._auth_header

        conn = http.client.HTTPConnection(self._connect_host, self._port, timeout=self._timeout)
        try:
            body = request.body if request.body else None
            conn.request(request.method, request.request_target, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read(_MAX_RESPONSE_BYTES + 1)
            if len(data) > _MAX_RESPONSE_BYTES:
                raise BootloaderEntryError(
                    f"SLZB-OS response from {self._display_host}:{self._port} exceeded {_MAX_RESPONSE_BYTES} bytes"
                )
            return resp.status, data
        finally:
            conn.close()

    async def _send_request(self, request: SlzbHttpRequest) -> tuple[int, bytes]:
        try:
            return await asyncio.to_thread(self._send_request_sync, request)
        except BootloaderEntryError:
            raise
        except (http.client.HTTPException, OSError) as err:
            raise BootloaderEntryError(
                f"SLZB-OS HTTP request to {self._display_host}:{self._port}{request.request_target} failed: {err}"
            ) from err

    async def detect_api_version(self) -> SlzbOsApiVersion:
        """Return the explicit or auto-detected SLZB-OS HTTP API version (cached).

        Probes in order: ``V3`` (``/api/v3/health``) -> ``V2`` (``/ha_info``) ->
        ``V1`` (``/api?action=0&page=0``), failing fast on ``401``/``403``/``5xx``.
        """
        if self._detected_version is not None:
            return self._detected_version

        probe_errors: list[str] = []
        for candidate in (SlzbOsApiVersion.V3, SlzbOsApiVersion.V2, SlzbOsApiVersion.V1):
            req = build_info_request(candidate)
            status, body = await self._send_request(req)
            try:
                parse_info_response(candidate, status, body)
            except SlzbWireError as err:
                if err.status in (401, 403):
                    raise BootloaderEntryError(
                        f"SLZB-OS authentication failed on {self._display_host}:{self._port}: {err}"
                    ) from err
                if err.status is not None and err.status >= 500:
                    raise BootloaderEntryError(
                        f"SLZB-OS server error on {self._display_host}:{self._port}: {err}"
                    ) from err
                probe_errors.append(f"{candidate.value}: {err}")
                continue

            if candidate is SlzbOsApiVersion.V1 and self._chip_index != 0:
                raise BootloaderEntryError(
                    f"SLZB-OS v1 on {self._display_host}:{self._port} is single-radio "
                    f"and only supports chip_index=0, got {self._chip_index}"
                )
            if candidate is SlzbOsApiVersion.V3 and self._chip_index > SLZB_V3_MAX_CHIP_INDEX:
                raise BootloaderEntryError(
                    f"SLZB-OS v3 on {self._display_host}:{self._port} supports chip_index "
                    f"0..{SLZB_V3_MAX_CHIP_INDEX}, got {self._chip_index}"
                )
            self._detected_version = candidate
            return candidate

        joined = "; ".join(probe_errors)
        raise BootloaderEntryError(f"SLZB-OS API detection failed on {self._display_host}:{self._port} ({joined})")

    async def _execute_action(
        self,
        transport: ByteTransport,
        *,
        action_name: str,
        request_builder: Callable[[SlzbOsApiVersion, int], SlzbHttpRequest],
    ) -> None:
        try:
            version = await self.detect_api_version()
            request = request_builder(version, self._chip_index)
            status, body = await self._send_request(request)
            parse_action_response(version, status, body)
            if self._settle_s > 0:
                await asyncio.sleep(self._settle_s)
            tcp_inner = unwrap_tcp_transport(transport)
            if tcp_inner is not None and not tcp_inner.is_connected:
                await tcp_inner.reconnect()
            await transport.clear_rx()
        except BootloaderEntryError:
            raise
        except (SlzbWireError, ValueError, TransportError, OSError) as err:
            raise BootloaderEntryError(
                f"SLZB-OS {action_name} on {self._display_host}:{self._port} failed: {err}"
            ) from err

    async def invoke(self, transport: ByteTransport) -> None:
        """Enter bootloader mode (implements :class:`~flashio.reset.ResetStrategy`)."""
        await self.enter_bootloader(transport)

    async def enter_bootloader(self, transport: ByteTransport) -> None:
        """Place the target SLZB-OS radio chip into bootloader mode (`ZB_BSL`)."""
        await self._execute_action(
            transport,
            action_name="enter_bootloader",
            request_builder=build_enter_bootloader_request,
        )

    async def reset_to_app(self, transport: ByteTransport) -> None:
        """Restart the target SLZB-OS radio chip back into application firmware (`ZB_RST`)."""
        await self._execute_action(
            transport,
            action_name="reset_to_app",
            request_builder=build_restart_radio_request,
        )
